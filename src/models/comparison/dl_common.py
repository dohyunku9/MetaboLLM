"""
Shared training engine for the deep-learning comparison baselines (MLP, FT-Transformer).

Both models are flat / graph-agnostic classifiers over the same H0-equivalent metabolite
features, and share:
  * the per-fold loop (case1: 5-fold CV with predictions pooled across folds; case2: a
    single 80/20 holdout) — identical to the GIN pipeline, which reports the LAST epoch's
    pooled predictions;
  * AdamW + CosineAnnealingLR, BCEWithLogitsLoss, gradient clipping, mini-batching that
    drops a trailing batch of <2 (so BatchNorm never sees a size-1 batch).

Per-fold feature preprocessing is fit on the training split only (via
`common.build_flat_features`), so there is no train/val leakage and each seed reproduces
the exact GIN split. A model is a plain `nn.Module` mapping the flat input `[B, D]` -> a
single logit `[B]`; the FT-Transformer reshapes the metabolite portion into tokens
internally, so the engine stays model-agnostic.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

from common.training import clear_gpu_memory
from common.metrics import accuracies
from sklearn.metrics import roc_auc_score

from models.comparison.shared import build_flat_features


def _train_epoch(model, X_train, y_train, optimizer, batch_size, max_grad_norm, generator):
    model.train()
    n = X_train.shape[0]
    perm = torch.randperm(n, generator=generator)  # CPU generator/tensor
    for start in range(0, n, batch_size):
        idx = perm[start:start + batch_size].to(X_train.device)
        if len(idx) < 2:
            continue  # BatchNorm needs >=2 samples
        xb, yb = X_train[idx], y_train[idx]
        optimizer.zero_grad()
        logits = model(xb)
        loss = F.binary_cross_entropy_with_logits(logits, yb)
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()


@torch.no_grad()
def _predict(model, X):
    model.eval()
    return torch.sigmoid(model(X)).cpu().numpy()


def run_folds(model_factory, node_input_dedup, covariates, outcome, fold_splits, case,
              use_covariates, device, *, epochs, lr, weight_decay, batch_size,
              max_grad_norm, eta_min, seed):
    """Train per fold and return pooled (last-epoch) validation probs and labels.

    `model_factory()` returns a fresh model each fold. Features are rebuilt per fold
    (train-fit preprocessing). Predictions from every fold's validation split are pooled,
    matching how GIN aggregates its CV / holdout predictions before scoring.
    """
    y_np = outcome.numpy().astype(np.float32) if isinstance(outcome, torch.Tensor) \
        else np.asarray(outcome, dtype=np.float32)

    pooled_probs, pooled_labels = [], []

    for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):
        clear_gpu_memory()

        X_all = build_flat_features(node_input_dedup, covariates, train_idx, case,
                                    use_covariates)
        X_all_t = torch.tensor(X_all, dtype=torch.float32, device=device)
        y_all_t = torch.tensor(y_np, dtype=torch.float32, device=device)

        train_idx_t = torch.as_tensor(train_idx, dtype=torch.long, device=device)
        val_idx_t = torch.as_tensor(val_idx, dtype=torch.long, device=device)
        X_train, y_train = X_all_t[train_idx_t], y_all_t[train_idx_t]
        X_val = X_all_t[val_idx_t]

        model = model_factory().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)
        # Per-fold CPU generator so shuffling is deterministic yet differs across folds.
        generator = torch.Generator().manual_seed(seed * 1000 + fold_idx)

        for _ in range(epochs):
            _train_epoch(model, X_train, y_train, optimizer, batch_size, max_grad_norm,
                         generator)
            scheduler.step()

        probs = _predict(model, X_val)
        pooled_probs.extend(probs.tolist())
        pooled_labels.extend(y_np[val_idx].astype(int).tolist())

        del model, optimizer, scheduler, X_all_t, y_all_t
        clear_gpu_memory()

    return pooled_probs, pooled_labels


def metrics_from_pooled(pooled_probs, pooled_labels):
    """Compute the 4 reported metrics from pooled predictions (GIN scoring)."""
    try:
        auc = roc_auc_score(pooled_labels, pooled_probs)
    except ValueError:
        auc = 0.5
    acc = accuracies(pooled_labels, pooled_probs, adaptive=True)
    return {
        'val_auc': float(auc),
        'val_accuracy': float(acc['accuracy']),
        'val_sensitivity': float(acc['sensitivity']),
        'val_specificity': float(acc['specificity']),
    }
