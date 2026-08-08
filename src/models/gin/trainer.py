"""
Training / evaluation engine for the GIN metabolite-graph classification pipeline.

Holds the per-epoch training step, per-sample evaluation, and the per-data-setting
cross-validation loop (LOOCV / StratifiedKFold / holdout). Input preprocessing is
dispatched by `args.case`; everything else is case-agnostic.
"""

import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data, Batch

from common.training import clear_gpu_memory
from models.gin.preprocessing import preprocess_node_input
from models.gin.data import create_data_object
from models.gin.model import GraphGIN


def train_epoch(model, data_list, train_idx, optimizer, device,
                batch_size=8, max_grad_norm=1.0):
    model.train()
    total_loss = 0
    num_batches = 0

    train_idx_shuffled = train_idx[torch.randperm(len(train_idx))]

    for batch_start in range(0, len(train_idx_shuffled), batch_size):
        batch_end = min(batch_start + batch_size, len(train_idx_shuffled))
        batch_indices = train_idx_shuffled[batch_start:batch_end].tolist()

        batch_data_list = [data_list[i] for i in batch_indices]

        batch_covariates = torch.stack([data_list[i].covariates for i in batch_indices]).to(device)
        batch_outcomes = torch.stack([data_list[i].outcome for i in batch_indices]).to(device)

        batch_data_list_clean = []
        for data in batch_data_list:
            data_clean = Data(x=data.x, edge_index=data.edge_index)
            batch_data_list_clean.append(data_clean)

        batch_data = Batch.from_data_list(batch_data_list_clean).to(device)
        batch_data.covariates = batch_covariates
        batch_data.outcome = batch_outcomes

        optimizer.zero_grad()

        graph_pred = model(batch_data)

        graph_pred_flat = graph_pred.squeeze(-1)
        target = batch_data.outcome.float()
        if target.dim() == 0:
            target = target.unsqueeze(0)

        loss = F.binary_cross_entropy_with_logits(
            graph_pred_flat,
            target
        )

        loss.backward()

        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        del batch_data, batch_covariates, batch_outcomes, batch_data_list_clean

    avg_loss = total_loss / num_batches

    return avg_loss


def evaluate(model, data_list, val_idx, device):
    model.eval()

    total_graph_loss = 0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for idx in val_idx:
            data = data_list[idx].to(device)

            graph_pred = model(data)

            graph_pred_flat = graph_pred.squeeze(-1)
            target = data.outcome.float()
            if target.dim() == 0:
                target = target.unsqueeze(0)
            graph_loss = F.binary_cross_entropy_with_logits(
                graph_pred_flat,
                target
            )
            total_graph_loss += graph_loss.item()

            prob = torch.sigmoid(graph_pred).item()
            all_probs.append(prob)
            all_labels.append(data.outcome.item())

            data = data.cpu()

    avg_graph_loss = total_graph_loss / len(val_idx)

    return {
        'graph_loss': avg_graph_loss,
        'probabilities': all_probs,
        'labels': all_labels
    }


def train_single_data_setting(data_dict, data_setting_name, args, device):
    """
    Train the classifier with LOOCV / StratifiedKFold / holdout for a SINGLE data
    setting. Input preprocessing is dispatched by args.case.
    """
    edge_index = data_dict['edge_index']
    node_input = data_dict['node_input']
    covariates = data_dict['covariates']
    outcome = data_dict['outcome']

    num_samples = outcome.shape[0]
    num_nodes = node_input.shape[1]

    save_dir = Path(args.save_dir) / data_setting_name
    save_dir.mkdir(parents=True, exist_ok=True)
    scalers_dir = save_dir / 'scalers'
    scalers_dir.mkdir(exist_ok=True)

    if isinstance(args.n_folds, float) and 0.0 < args.n_folds < 1.0:
        indices = np.arange(num_samples)
        train_idx, val_idx = train_test_split(
            indices,
            train_size=args.n_folds,
            stratify=outcome.numpy(),
            random_state=args.seed
        )
        fold_splits = [(train_idx, val_idx)]
    elif args.n_folds == -1:
        cv = LeaveOneOut()
        fold_splits = list(cv.split(np.zeros(num_samples)))
    else:
        cv = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
        fold_splits = list(cv.split(np.zeros(num_samples), outcome.numpy()))
    n_folds = len(fold_splits)

    epoch_metrics_storage = {epoch: {
        'train_graph': [],
        'val_graph': [],
        'probs': [], 'labels': [], 'learning_rates': []
    } for epoch in range(args.epochs)}

    for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):
        if isinstance(args.n_folds, float) and 0.0 < args.n_folds < 1.0:
            print(f"\n--- Holdout Split | Train: {len(train_idx)} samples, Test: {len(val_idx)} samples ---")
        elif args.n_folds == -1:
            print(f"\n--- LOOCV Fold {fold_idx + 1}/{n_folds} | "
                  f"Train: {len(train_idx)} samples, Test: sample idx {val_idx[0]} ---")
        else:
            print(f"\n--- Fold {fold_idx + 1}/{n_folds} | "
                  f"Train: {len(train_idx)} samples, Val: {len(val_idx)} samples ---")

        clear_gpu_memory()

        has_covariates = covariates.shape[1] > 0 and args.use_covariates
        if has_covariates:
            # age-only -> [0]; (age,bmi) 7-col -> [0, 2]
            continuous_covariate_indices = [i for i in (0, 2) if i < covariates.shape[1]]
            covariate_scaler = StandardScaler()

        # node_input normalization (case dispatch)
        node_input_norm = preprocess_node_input(
            node_input, train_idx, args.case, scalers_dir, fold_idx
        )

        if has_covariates:
            train_continuous_covariates = covariates[train_idx][:, continuous_covariate_indices].numpy()
            covariate_scaler.fit(train_continuous_covariates)
            with open(scalers_dir / f'covariate_scaler_fold_{fold_idx}.pkl', 'wb') as f:
                pickle.dump(covariate_scaler, f)
            covariates_normalized = covariates.clone()
            continuous_scaled = covariate_scaler.transform(
                covariates[:, continuous_covariate_indices].numpy()
            )
            covariates_normalized[:, continuous_covariate_indices] = torch.tensor(
                continuous_scaled,
                dtype=torch.float32
            )
        else:
            covariates_normalized = covariates

        data_list = []
        for sample_idx in range(num_samples):
            data = create_data_object(
                edge_index,
                node_input_norm,
                covariates_normalized,
                outcome,
                sample_idx
            )
            data_list.append(data)

        clinical_dim = covariates.shape[1] if args.use_covariates else 0
        model = GraphGIN(
            num_nodes=num_nodes,
            # Use the POST-preprocessing feature dim. For case 1, raw node_input is
            # 2-dim (V1, V2) but preprocess_node_input expands it to 3-dim
            # (log2_V1, log2_V2, diff); for case 2 the dim is unchanged. So
            # node_input_norm.shape[2] is the correct general form for both cases.
            node_input_dim=node_input_norm.shape[2],
            hidden_dim=args.hidden_dim,
            num_gnn_layers=args.num_gnn_layers,
            clinical_dim=clinical_dim,
            dropout=args.dropout,
            use_covariates=args.use_covariates,
            readout_dim=args.readout_dim
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.eta_min)

        train_idx_tensor = torch.tensor(train_idx)

        for epoch in range(args.epochs):
            train_loss = train_epoch(
                model, data_list, train_idx_tensor, optimizer, device,
                batch_size=args.batch_size,
                max_grad_norm=args.max_grad_norm
            )

            val_results = evaluate(model, data_list, val_idx, device)

            scheduler.step()

            epoch_metrics_storage[epoch]['train_graph'].append(train_loss)
            epoch_metrics_storage[epoch]['val_graph'].append(val_results['graph_loss'])
            epoch_metrics_storage[epoch]['probs'].extend(val_results['probabilities'])
            epoch_metrics_storage[epoch]['labels'].extend(val_results['labels'])
            epoch_metrics_storage[epoch]['learning_rates'].append(scheduler.get_last_lr()[0])

            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{args.epochs} | "
                      f"Train Loss: {train_loss:.4f} | "
                      f"Val Graph Loss: {val_results['graph_loss']:.4f}")

        if getattr(args, 'save_models', False):
            models_dir = save_dir / 'models'
            models_dir.mkdir(exist_ok=True)
            model_path = models_dir / f'model_fold_{fold_idx}_seed_{args.seed}.pt'
            torch.save(model.state_dict(), model_path)
            print(f"  Saved model state_dict to {model_path}")

        del model, optimizer, scheduler, data_list
        clear_gpu_memory()

    return epoch_metrics_storage
