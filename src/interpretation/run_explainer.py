#!/usr/bin/env python3
"""
GIN interpretation: per-fold/holdout GraphGIN training + custom GNNExplainer.

Adapted from the GCN Graph U-Net explainer to the final GraphGIN model
(classification-only, no pooling, single-logit forward). Methodology
(--n_folds selects the mode, matching models/gin/trainer.py's convention):

  case1 (--n_folds 5, int): 5-fold StratifiedKFold, matching scripts/gin/run_case1.sh.
  For each fold: train GraphGIN on the train split, then run GNNExplainer
  (instance-level) on the held-out validation samples. Every sample ends up
  explained by a model that did NOT train on it (out-of-fold).

  case2 (--n_folds 0.8, float in (0,1)): single 80/20 holdout split, matching
  scripts/gin/run_case2.sh. Train GraphGIN on the train split, then run
  GNNExplainer on the TRAIN split samples only (in-sample) -- a single
  holdout has no out-of-fold coverage structure, so the held-out 20% test
  split is reserved purely for the performance metrics in
  training_metrics.json and is never explained.

This script is meant to be run once per seed (results nest under
`seed_<seed>/`); src/interpretation/aggregate_seed_explanations.py then averages
node/edge importance across seeds into the case-root CSVs the downstream
scripts consume.

Importance is mapped to metabolites via mt_to_nodes and written to
`results/gin/explain/<case>/seed_<seed>/` in the same file layout the
downstream analysis scripts (analyze_explanations / pathway_enrichment /
precision_k_curve) consume once aggregated to the case-root by
aggregate_seed_explanations.py.

GIN-specific changes vs the GCN original:
  * model            : GCNGraphUNet -> models.gin.model.GraphGIN
  * preprocessing    : FlattenedScaler/node_output -> models.gin.preprocessing
  * training         : reuse models.gin.trainer.train_epoch / evaluate (BCE)
  * edge-mask inject : GCNConv edge_weight hook -> PyG set_masks/clear_masks
                       (generic MessagePassing edge masking; supports GINConv)
  * encoder embed    : conv_layers[0] -> gin_layers[0] + relu + norm_layers[0]

Usage:
    PYTHONPATH=src python src/interpretation/run_explainer.py \
        --case 1 --data_setting case1/embedding_topk_200 --n_folds 5 --seed 0
    PYTHONPATH=src python src/interpretation/run_explainer.py \
        --case 2 --data_setting case2/embedding_topk_100 --n_folds 0.8 --seed 0 \
        --hidden_dim 56 --num_gnn_layers 2 --dropout 0.7 --lr 0.00015 \
        --readout_dim 48 --batch_size 16 --weight_decay 0.008
"""

import argparse
import json
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.data import Data
from torch_geometric.explain.algorithm.utils import set_masks, clear_masks

from common.training import set_seed, clear_gpu_memory
from common.metrics import accuracies
from common.cli import str2bool, n_folds_type
from models.gin.model import GraphGIN
from models.gin.preprocessing import preprocess_node_input
from models.gin.data import load_gnn_data, create_data_object
from models.gin.trainer import train_epoch, evaluate
from interpretation import annotate


# ═══════════════════════════════════════════════════════════════════════
# FORWARD UTILITIES (GIN)
# ═══════════════════════════════════════════════════════════════════════


def forward_graph_cls(model, x, edge_index, batch, edge_mask=None, covariates=None):
    """
    Forward pass returning the graph-classification logit (scalar per graph).
    Optionally injects ``edge_mask`` into every GIN message-passing layer via
    PyG's set_masks/clear_masks (GraphGIN.forward returns a single logit).
    """
    data = Data(x=x, edge_index=edge_index)
    data.batch = batch
    if covariates is not None:
        data.covariates = covariates

    if edge_mask is not None:
        set_masks(model, edge_mask, edge_index, apply_sigmoid=False)
    try:
        graph_pred = model(data)
    finally:
        if edge_mask is not None:
            clear_masks(model)

    return graph_pred.squeeze()


# ═══════════════════════════════════════════════════════════════════════
# GNNExplainer (instance-level)
# ═══════════════════════════════════════════════════════════════════════


def run_gnnexplainer(model, data, device, epochs=200, lr=0.01,
                     node_size_coeff=0.005, edge_size_coeff=0.005,
                     ent_coeff=1.0):
    """Learn per-node and per-edge importance masks for a single graph."""
    model.eval()

    x = data.x.clone().to(device)
    edge_index = data.edge_index.clone().to(device)
    batch = torch.zeros(x.size(0), dtype=torch.long, device=device)
    covs = (data.covariates.unsqueeze(0).to(device)
            if hasattr(data, 'covariates') and data.covariates.numel() > 0 else None)

    num_nodes = x.size(0)
    num_edges = edge_index.size(1)

    with torch.no_grad():
        orig_logit = forward_graph_cls(model, x, edge_index, batch, covariates=covs)
        orig_prob = torch.sigmoid(orig_logit).detach()

    node_mask_param = nn.Parameter(torch.randn(num_nodes, 1, device=device) * 0.1)
    edge_mask_param = nn.Parameter(torch.randn(num_edges, device=device) * 0.1)
    optimizer = torch.optim.Adam([node_mask_param, edge_mask_param], lr=lr)

    for _ in range(epochs):
        optimizer.zero_grad()

        node_mask = torch.sigmoid(node_mask_param)
        edge_mask = torch.sigmoid(edge_mask_param)

        masked_logit = forward_graph_cls(
            model, x * node_mask, edge_index, batch, edge_mask=edge_mask, covariates=covs
        )

        loss_fid = F.binary_cross_entropy_with_logits(
            masked_logit.unsqueeze(0), orig_prob.unsqueeze(0)
        )
        loss_size = node_size_coeff * node_mask.sum() + edge_size_coeff * edge_mask.sum()
        eps = 1e-8
        ent_n = -node_mask * torch.log(node_mask + eps) \
                - (1 - node_mask) * torch.log(1 - node_mask + eps)
        ent_e = -edge_mask * torch.log(edge_mask + eps) \
                - (1 - edge_mask) * torch.log(1 - edge_mask + eps)
        loss_ent = ent_coeff * (ent_n.mean() + ent_e.mean())

        loss = loss_fid + loss_size + loss_ent
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        node_imp = torch.sigmoid(node_mask_param).squeeze().cpu().numpy()
        edge_imp = torch.sigmoid(edge_mask_param).cpu().numpy()
    return node_imp, edge_imp


# ═══════════════════════════════════════════════════════════════════════
# DATA PREPROCESSING (mirrors models.gin.trainer per-fold logic)
# ═══════════════════════════════════════════════════════════════════════


def preprocess_fold(data_dict, train_idx, case, use_covariates, scalers_dir, fold_idx):
    """Fit node + covariate scalers on the train split, return the Data list."""
    edge_index = data_dict['edge_index']
    node_input = data_dict['node_input']
    covariates = data_dict['covariates']
    outcome = data_dict['outcome']
    num_samples = outcome.shape[0]

    node_input_norm = preprocess_node_input(node_input, train_idx, case, scalers_dir, fold_idx)

    has_cov = covariates.shape[1] > 0 and use_covariates
    if has_cov:
        cont_idx = [i for i in (0, 2) if i < covariates.shape[1]]
        cov_scaler = StandardScaler().fit(covariates[train_idx][:, cont_idx].numpy())
        covariates_norm = covariates.clone()
        covariates_norm[:, cont_idx] = torch.tensor(
            cov_scaler.transform(covariates[:, cont_idx].numpy()), dtype=torch.float32)
    else:
        covariates_norm = covariates

    data_list = [
        create_data_object(edge_index, node_input_norm, covariates_norm, outcome, i)
        for i in range(num_samples)
    ]
    return data_list, node_input_norm.shape[2]


# ═══════════════════════════════════════════════════════════════════════
# RESULT AGGREGATION
# ═══════════════════════════════════════════════════════════════════════
#
# Importance is reported at NODE granularity (one row per graph node ==
# one candidate compound / final_input_df row). KEGG/HMDB/PubChem/m-z_rt are
# attached as annotation columns; nodes are never merged by a coarser ID, so
# distinct measured features stay distinct and no spurious self edges arise.


def aggregate_node_importance(all_node_imp, node_ann, num_nodes):
    """Average per-sample node importance -> per-node ranking with IDs."""
    sample_ids = sorted(all_node_imp.keys())
    mat = np.stack([all_node_imp[i] for i in sample_ids])
    avg = mat.mean(axis=0)
    std = mat.std(axis=0)
    mx = mat.max(axis=0)

    records = []
    for node_idx in range(num_nodes):
        a = node_ann.loc[node_idx] if node_idx in node_ann.index else None
        records.append({
            'node_index': node_idx,
            'mt': a['mt'] if a is not None else None,
            'kegg': a['kegg'] if a is not None else None,
            'hmdb': a['hmdb'] if a is not None else None,
            'pubchem': a['pubchem'] if a is not None else None,
            'importance_mean': float(avg[node_idx]),
            'importance_std': float(std[node_idx]),
            'importance_max': float(mx[node_idx]),
        })

    df = pd.DataFrame(records)
    df = df.sort_values('importance_mean', ascending=False).reset_index(drop=True)
    df.insert(0, 'rank', range(1, len(df) + 1))
    return df


def aggregate_edge_importance(all_edge_imp, edge_index, node_ann):
    """Average per-sample edge importance -> per node-pair ranking with IDs.

    Bidirectional edges are collapsed into undirected node pairs; endpoints are
    always distinct graph nodes (no ID-level merging, no self edges).
    """
    ei = edge_index.numpy() if hasattr(edge_index, 'numpy') else np.asarray(edge_index)

    sample_ids = sorted(all_edge_imp.keys())
    mat = np.stack([all_edge_imp[i] for i in sample_ids])
    avg = mat.mean(axis=0)

    pair_imp = {}
    for i in range(ei.shape[1]):
        src, dst = int(ei[0, i]), int(ei[1, i])
        pair_imp.setdefault(tuple(sorted((src, dst))), []).append(avg[i])

    def ann(node_idx, field):
        return node_ann.loc[node_idx, field] if node_idx in node_ann.index else None

    records = []
    for (a, b), imps in pair_imp.items():
        records.append({
            'source_node': a,
            'target_node': b,
            'source_mt': ann(a, 'mt'),
            'target_mt': ann(b, 'mt'),
            'source_kegg': ann(a, 'kegg'),
            'target_kegg': ann(b, 'kegg'),
            'source_hmdb': ann(a, 'hmdb'),
            'target_hmdb': ann(b, 'hmdb'),
            'source_pubchem': ann(a, 'pubchem'),
            'target_pubchem': ann(b, 'pubchem'),
            'importance_mean': float(np.mean(imps)),
            'num_edges': len(imps),
        })

    df = pd.DataFrame(records)
    df = df.sort_values('importance_mean', ascending=False).reset_index(drop=True)
    df.insert(0, 'rank', range(1, len(df) + 1))
    return df


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════


def parse_args():
    p = argparse.ArgumentParser(description='GIN interpretation (GNNExplainer)')

    # Data
    p.add_argument('--case', type=int, choices=[1, 2], required=True)
    p.add_argument('--data_base_dir', type=str, default='data/graphs')
    p.add_argument('--data_setting', type=str, default='case1/embedding_topk_200')

    # GraphGIN (defaults = best case1 config; pass case2 config on the CLI)
    p.add_argument('--hidden_dim', type=int, default=96)
    p.add_argument('--num_gnn_layers', type=int, default=3)
    p.add_argument('--dropout', type=float, default=0.5)
    p.add_argument('--readout_dim', type=int, default=32)
    p.add_argument('--use_covariates', type=str2bool, default=True)

    # Training
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--lr', type=float, default=6e-4)
    p.add_argument('--weight_decay', type=float, default=1e-2)
    p.add_argument('--max_grad_norm', type=float, default=1.0)
    p.add_argument('--eta_min', type=float, default=1e-6)

    # CV: case1 = 5-fold StratifiedKFold (int >= 2); case2 = 80/20 holdout
    # (0 < float < 1 -> train_test_split train ratio), matching trainer.py.
    p.add_argument('--n_folds', type=n_folds_type, default=5)
    p.add_argument('--seed', type=int, default=0)

    # GNNExplainer hyper-parameters
    p.add_argument('--gnn_exp_epochs', type=int, default=200)
    p.add_argument('--gnn_exp_lr', type=float, default=0.01)
    p.add_argument('--gnn_exp_node_size', type=float, default=0.005)
    p.add_argument('--gnn_exp_edge_size', type=float, default=0.005)
    p.add_argument('--gnn_exp_ent', type=float, default=1.0)

    # I/O
    p.add_argument('--result_dir', type=str, default=None,
                   help='Default: <repo>/results/gin/explain/case<case>/seed_<seed> '
                        '(nested per seed so multi-seed runs do not overwrite each '
                        'other; pass this explicitly to write directly at the '
                        'case-root for a one-off manual run)')
    p.add_argument('--device', type=str, default=None)

    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ── Load data ─────────────────────────────────────────────────────
    data_dir = Path(args.data_base_dir) / args.data_setting
    data_dict = load_gnn_data(str(data_dir))
    mt_to_nodes = np.load(data_dir / 'mt_to_nodes.npy', allow_pickle=True).item()
    patient_ids = np.load(data_dir / 'patient_ids.npy', allow_pickle=True)

    # Node -> compound-ID annotation (node index == final_input_df row index).
    node_ann = annotate.load_node_annotation(args.case)

    edge_index = data_dict['edge_index']
    outcome = data_dict['outcome']
    num_samples = outcome.shape[0]
    num_nodes = data_dict['node_input'].shape[1]

    print(f"Case {args.case} | Samples: {num_samples} | Nodes: {num_nodes} | "
          f"Edges: {edge_index.shape[1]} | Metabolites(mt): {len(mt_to_nodes)}")

    # ── Fold splits ──────────────────────────────────────────────────
    # case1: n_folds is an int >= 2 -> StratifiedKFold, explanations are
    #   computed out-of-fold (every sample explained by a model that did NOT
    #   train on it).
    # case2: n_folds is a float in (0, 1) -> single 80/20 holdout split
    #   (matches scripts/gin/run_case2.sh's --n_folds 0.8); explanations are
    #   computed in-sample on the TRAIN split only, since a single holdout
    #   split has no out-of-fold coverage structure. The held-out test split
    #   is still used for the performance metrics in training_metrics.json.
    if isinstance(args.n_folds, float) and 0.0 < args.n_folds < 1.0:
        indices = np.arange(num_samples)
        train_idx, val_idx = train_test_split(
            indices, train_size=args.n_folds,
            stratify=outcome.numpy(), random_state=args.seed)
        fold_splits = [(train_idx, val_idx)]
        is_holdout = True
    else:
        skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
        fold_splits = list(skf.split(np.zeros(num_samples), outcome.numpy()))
        is_holdout = False

    if args.result_dir is None:
        repo_root = Path(__file__).resolve().parents[2]
        result_dir = repo_root / 'results' / 'gin' / 'explain' / f'case{args.case}' / f'seed_{args.seed}'
    else:
        result_dir = Path(args.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    fold_info = {
        'n_folds': len(fold_splits), 'seed': args.seed, 'case': args.case,
        'data_setting': args.data_setting, 'is_holdout': is_holdout,
        'splits': [(t.tolist(), v.tolist()) for t, v in fold_splits],
    }
    with open(result_dir / 'fold_splits.json', 'w') as f:
        json.dump(fold_info, f, indent=2)

    # ── Storage ───────────────────────────────────────────────────────
    gnn_node_imp, gnn_edge_imp = {}, {}
    fold_metrics = {}
    all_fold_probs, all_fold_labels = [], []

    scalers_tmp = tempfile.mkdtemp(prefix='gin_explain_scalers_')

    # ══════════════════════════════════════════════════════════════════
    # PER-FOLD LOOP
    # ══════════════════════════════════════════════════════════════════
    for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):
        print(f"\n{'='*60}")
        print(f"Fold {fold_idx+1}/{len(fold_splits)}  |  "
              f"train={len(train_idx)}  val={len(val_idx)}")
        print(f"{'='*60}")
        clear_gpu_memory()

        data_list, input_dim = preprocess_fold(
            data_dict, train_idx, args.case, args.use_covariates,
            Path(scalers_tmp), fold_idx)

        clinical_dim = data_dict['covariates'].shape[1] if args.use_covariates else 0
        model = GraphGIN(
            num_nodes=num_nodes,
            node_input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            num_gnn_layers=args.num_gnn_layers,
            clinical_dim=clinical_dim,
            dropout=args.dropout,
            use_covariates=args.use_covariates,
            readout_dim=args.readout_dim,
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                      weight_decay=args.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.eta_min)
        train_idx_t = torch.tensor(train_idx)
        explain_idx = train_idx if is_holdout else val_idx

        # ── Train ─────────────────────────────────────────────────────
        print("\n  Training...")
        for epoch in range(args.epochs):
            tr_loss = train_epoch(model, data_list, train_idx_t, optimizer, device,
                                  batch_size=args.batch_size, max_grad_norm=args.max_grad_norm)
            val_res = evaluate(model, data_list, val_idx, device)
            scheduler.step()
            if (epoch + 1) % 10 == 0:
                print(f"    Epoch {epoch+1:3d}/{args.epochs} | "
                      f"train_loss={tr_loss:.4f} | val_loss={val_res['graph_loss']:.4f}")

        fold_metrics[fold_idx] = {
            'val_probs': [float(p) for p in val_res['probabilities']],
            'val_labels': [int(l) for l in val_res['labels']],
            'val_graph_loss': val_res['graph_loss'],
        }
        all_fold_probs.extend(val_res['probabilities'])
        all_fold_labels.extend(val_res['labels'])

        # ── GNNExplainer on explain_idx samples ───────────────────────
        # train (in-sample, holdout mode) vs val (out-of-fold, k-fold mode).
        # Re-seed right before this phase so GNNExplainer's own mask-param
        # initialization is tied directly to --seed, independent of how many
        # RNG draws the training loop above happened to consume.
        set_seed(args.seed)
        mode_label = 'train (in-sample)' if is_holdout else 'val (out-of-fold)'
        print(f"\n  GNNExplainer on {len(explain_idx)} {mode_label} samples ...")
        model.eval()
        for i, idx in enumerate(explain_idx):
            n_imp, e_imp = run_gnnexplainer(
                model, data_list[idx], device,
                epochs=args.gnn_exp_epochs, lr=args.gnn_exp_lr,
                node_size_coeff=args.gnn_exp_node_size,
                edge_size_coeff=args.gnn_exp_edge_size,
                ent_coeff=args.gnn_exp_ent,
            )
            gnn_node_imp[int(idx)] = n_imp
            gnn_edge_imp[int(idx)] = e_imp
            if (i + 1) % 10 == 0 or i + 1 == len(explain_idx):
                print(f"    {i+1}/{len(explain_idx)} done")

        del model, optimizer, scheduler, data_list
        clear_gpu_memory()

    # ══════════════════════════════════════════════════════════════════
    # AGGREGATION
    # ══════════════════════════════════════════════════════════════════
    print(f"\n{'='*60}\nAggregating results ...\n{'='*60}")

    try:
        agg_auc = roc_auc_score(all_fold_labels, all_fold_probs)
    except ValueError:
        agg_auc = float('nan')
    agg_acc = accuracies(all_fold_labels, all_fold_probs, adaptive=True)
    fold_metrics['aggregate'] = {
        'val_auc': agg_auc,
        'val_accuracy': agg_acc['accuracy'],
        'val_sensitivity': agg_acc['sensitivity'],
        'val_specificity': agg_acc['specificity'],
    }
    with open(result_dir / 'training_metrics.json', 'w') as f:
        json.dump({str(k): v for k, v in fold_metrics.items()}, f, indent=2)
    agg_label = 'holdout' if is_holdout else f'{len(fold_splits)}-fold'
    print(f"\nAggregate {agg_label}  AUC={agg_auc:.4f}  Acc={agg_acc['accuracy']:.4f}  "
          f"Sens={agg_acc['sensitivity']:.4f}  Spec={agg_acc['specificity']:.4f}")

    gnn_node_df = aggregate_node_importance(gnn_node_imp, node_ann, num_nodes)
    gnn_node_df.to_csv(result_dir / 'gnnexplainer_node_importance.csv', index=False)
    print(f"\n--- GNNExplainer Node Importance (top 20) ---")
    print(gnn_node_df.head(20).to_string(index=False))

    gnn_edge_df = aggregate_edge_importance(gnn_edge_imp, edge_index, node_ann)
    gnn_edge_df.to_csv(result_dir / 'gnnexplainer_edge_importance.csv', index=False)
    print(f"\n--- GNNExplainer Edge Importance (top 20) ---")
    print(gnn_edge_df.head(20).to_string(index=False))

    with open(result_dir / 'raw_importance.pkl', 'wb') as f:
        pickle.dump({
            'gnn_node_imp': gnn_node_imp,
            'gnn_edge_imp': gnn_edge_imp,
            'mt_to_nodes': mt_to_nodes,
            'edge_index': edge_index.numpy(),
            'patient_ids': patient_ids,
            'fold_metrics': fold_metrics,
        }, f)

    print(f"\nAll results saved to {result_dir}/")
    for fp in sorted(result_dir.iterdir()):
        print(f"  {fp.name}")
    print("\nDONE!")


if __name__ == '__main__':
    main()
