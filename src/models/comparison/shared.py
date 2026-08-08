"""
Shared utilities for the graph-agnostic comparison baselines (MLP / FT-Transformer / ML).

Everything here is designed so that the baselines see EXACTLY the same data as the GIN
pipeline (same seed -> same StratifiedKFold folds / same 80-20 holdout, same H0-equivalent
feature preprocessing), just without the graph:

  * `load_comparison_data`   - load a data setting and collapse duplicated nodes down to the
                               unique original metabolites (case1: 1100 nodes -> 590 unique;
                               case2: 537 nodes, already unique).
  * `preprocess_flat`        - reproduce GIN's H0 node-feature preprocessing (case1: pooled
                               half-min + log2 + diff + intensity/diff dual scaler; case2:
                               half-min + natural log + single scaler), fit on train only,
                               then flatten to [n_patients, n_features].
  * `scale_covariates`       - standardize continuous covariates (age / bmi) on train only.
  * `make_fold_splits`       - byte-identical split logic to models/gin/trainer.py.
  * `save_result_locked`     - concurrency-safe JSON accumulation (config -> seeds -> ...).

The preprocessing reuses the pure transform helpers from `models.gin.preprocessing` so the
math is identical to the GIN H0 readout; only the per-fold scaler *pickling* is skipped
(the baselines fit scalers inline and do not need to persist them).
"""

import os
import json
import time
import fcntl
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, train_test_split

from models.gin.data import load_gnn_data
from models.gin.preprocessing import (
    compute_combined_halfmin_per_node,
    apply_combined_halfmin_log2,
    compute_half_min_per_node,
    apply_halfmin_log,
)


# ── Data loading + metabolite de-duplication ──────────────────────────────────

def dedupe_metabolites(node_input: torch.Tensor, data_dir: str) -> torch.Tensor:
    """Collapse duplicated graph nodes down to the unique original metabolites.

    `mt_to_nodes.npy` maps each metabolite -> list of node ids that carry its (identical)
    feature row. We keep the FIRST node id of each metabolite (dict-insertion order, which
    is stable), so `node_input [P, N, F]` -> `[P, U, F]` with U = number of metabolites.
    For case2 (N == U) this is a harmless permutation to metabolite order.
    """
    mt_to_nodes_path = Path(data_dir) / 'mt_to_nodes.npy'
    mt_to_nodes = np.load(mt_to_nodes_path, allow_pickle=True).item()
    first_nodes = [nodes[0] for nodes in mt_to_nodes.values()]
    return node_input[:, first_nodes, :].contiguous()


def load_comparison_data(data_dir: str):
    """Load one data setting and return unique-metabolite tensors.

    Returns dict: {node_input (deduped) [P, U, F], covariates [P, C], outcome [P], metadata}.
    """
    data = load_gnn_data(data_dir)
    node_input_dedup = dedupe_metabolites(data['node_input'], data_dir)
    print(f"  - De-duped metabolites: {data['node_input'].shape[1]} nodes "
          f"-> {node_input_dedup.shape[1]} unique metabolites")
    return {
        'node_input': node_input_dedup,
        'covariates': data['covariates'],
        'outcome': data['outcome'],
        'metadata': data['metadata'],
    }


# ── Flat feature preprocessing (GIN H0 equivalent, train-fit only) ────────────

def preprocess_node_norm(node_input_dedup: torch.Tensor, train_idx, case: int) -> np.ndarray:
    """Return the normalized per-metabolite feature tensor `[P, U, C]` (no covariates).

    Reuses the exact H0 transforms from models.gin.preprocessing, fit on `train_idx` only:
      case 1: pooled per-node V1+V2 half-min -> log2 -> diff=log2(V1)-log2(V2) 3rd col ->
              intensity/diff dual StandardScaler (intensity = V1,V2 fit together).  -> C = 3
      case 2: per-node half-min -> natural log -> single StandardScaler.             -> C = 1

    `preprocess_flat` flattens this to `[P, U*C]` for the MLP/ML baselines; the
    FT-Transformer consumes the un-flattened `[P, U, C]` token form directly.
    """
    num_patients, num_nodes, node_features = node_input_dedup.shape
    all_np = node_input_dedup.numpy()
    train_np = node_input_dedup[train_idx].numpy()

    if case == 1:
        half_min = compute_combined_halfmin_per_node(train_np)
        log2_v1_all, log2_v2_all = apply_combined_halfmin_log2(all_np, half_min)
        diff_all = log2_v1_all - log2_v2_all
        node_log = np.stack([log2_v1_all, log2_v2_all, diff_all], axis=-1)  # [P, U, 3]

        intensity_scaler = StandardScaler()
        diff_scaler = StandardScaler()
        train_2d = node_log[train_idx].reshape(-1, 3)
        intensity_scaler.fit(train_2d[:, :2].reshape(-1, 1))  # V1, V2 fit together
        diff_scaler.fit(train_2d[:, 2:].reshape(-1, 1))       # diff fit alone

        all_2d = node_log.reshape(-1, 3)
        n_rows = all_2d.shape[0]
        intensity_norm = intensity_scaler.transform(all_2d[:, :2].reshape(-1, 1)).reshape(n_rows, 2)
        diff_norm = diff_scaler.transform(all_2d[:, 2:].reshape(-1, 1)).reshape(n_rows, 1)
        norm_2d = np.concatenate([intensity_norm, diff_norm], axis=1)
        node_norm = norm_2d.reshape(num_patients, num_nodes, 3)

    elif case == 2:
        half_min = compute_half_min_per_node(train_np)
        all_log = apply_halfmin_log(all_np, half_min)  # [P, U, 1]

        node_scaler = StandardScaler()
        n_train = len(train_idx)
        node_scaler.fit(all_log[train_idx].reshape(n_train, -1))
        node_norm = node_scaler.transform(
            all_log.reshape(num_patients, -1)
        ).reshape(num_patients, num_nodes, node_features)

    else:
        raise ValueError(f"Unknown case: {case} (expected 1 or 2)")

    return node_norm.astype(np.float32)


def preprocess_flat(node_input_dedup: torch.Tensor, train_idx, case: int) -> np.ndarray:
    """Flattened metabolite feature matrix `[P, U*C]` (no covariates) for MLP / ML."""
    node_norm = preprocess_node_norm(node_input_dedup, train_idx, case)
    return node_norm.reshape(node_norm.shape[0], -1)


def token_feature_dim(node_input_dedup: torch.Tensor, case: int) -> int:
    """Per-metabolite feature dim AFTER preprocessing (matches preprocess_node_norm's C).

    case1 expands raw (V1, V2) -> (log2_v1, log2_v2, diff) = 3; case2 keeps the raw dim
    (=1). The DL trainers must size their layers from THIS (post-preprocessing) dim, not
    from the raw `node_input.shape[2]`.
    """
    return 3 if case == 1 else node_input_dedup.shape[2]


def build_flat_features(node_input_dedup, covariates, train_idx, case, use_covariates):
    """Full DL input matrix `[P, U*C (+ C_cov)]`: flat metabolite features (+ covariates).

    Covariates are appended to the flat vector (DL concatenation point). ML appends
    covariates AFTER PLS instead, so it calls `preprocess_flat` / `scale_covariates`
    separately rather than this helper.
    """
    X = preprocess_flat(node_input_dedup, train_idx, case)  # [P, U*C]
    if use_covariates and covariates.shape[1] > 0:
        cov = scale_covariates(covariates, train_idx)       # [P, C_cov]
        X = np.concatenate([X, cov], axis=1)
    return X.astype(np.float32)


def continuous_covariate_indices(cov_dim: int):
    """Continuous covariate column indices, matching models/gin/trainer.py.

    age (0) is always continuous; bmi (2) is continuous when present (case1 7-col set).
    The remaining columns are binary and are left unscaled.
    """
    return [i for i in (0, 2) if i < cov_dim]


def scale_covariates(covariates: torch.Tensor, train_idx) -> np.ndarray:
    """Standardize continuous covariate columns on train only; return `[P, C]` float32."""
    cov = covariates.numpy().astype(np.float32).copy()
    cont_idx = continuous_covariate_indices(cov.shape[1])
    if cont_idx:
        scaler = StandardScaler()
        scaler.fit(cov[train_idx][:, cont_idx])
        cov[:, cont_idx] = scaler.transform(cov[:, cont_idx])
    return cov


# ── Split logic (identical to models/gin/trainer.py) ──────────────────────────

def make_fold_splits(outcome, n_folds, seed):
    """Return a list of (train_idx, val_idx). Byte-identical to trainer.py:139-153.

    n_folds:  0<float<1 -> single stratified holdout (train ratio);
              -1 -> LOOCV; int>=2 -> StratifiedKFold(shuffle=True).
    """
    y = outcome.numpy() if isinstance(outcome, torch.Tensor) else np.asarray(outcome)
    num_samples = len(y)

    if isinstance(n_folds, float) and 0.0 < n_folds < 1.0:
        indices = np.arange(num_samples)
        train_idx, val_idx = train_test_split(
            indices, train_size=n_folds, stratify=y, random_state=seed
        )
        return [(train_idx, val_idx)]
    elif n_folds == -1:
        return list(LeaveOneOut().split(np.zeros(num_samples)))
    else:
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(cv.split(np.zeros(num_samples), y))


# ── Concurrency-safe JSON writer (ported from the reference train_ml_case2.py) ─

def save_result_locked(result_path, config_key, params, seed_key, payload,
                       retries: int = 8, retry_sleep: float = 0.5) -> None:
    """Accumulate results into `config_key -> {'params', 'seeds': {seed_key: payload}}`.

    Safe for concurrent writers (SLURM arrays): a sidecar `.lock` file serializes access
    and an atomic temp-write + os.replace guarantees a reader never sees a partial file.
    Reads are retried to tolerate transient partial reads on network filesystems.
    """
    result_path = Path(result_path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = result_path.with_suffix(result_path.suffix + '.lock')

    last_err = None
    for _ in range(retries):
        try:
            with open(lock_path, 'a+') as lock_f:
                fcntl.flock(lock_f, fcntl.LOCK_EX)
                try:
                    all_results = {}
                    if result_path.exists():
                        content = result_path.read_text().strip()
                        if content:
                            all_results = json.loads(content)

                    if config_key not in all_results:
                        all_results[config_key] = {'params': params, 'seeds': {}}
                    all_results[config_key]['seeds'][seed_key] = payload

                    tmp_path = result_path.with_suffix(
                        result_path.suffix + f'.tmp.{os.getpid()}'
                    )
                    with open(tmp_path, 'w') as tf:
                        json.dump(all_results, tf, indent=2)
                        tf.flush()
                        os.fsync(tf.fileno())
                    os.replace(tmp_path, result_path)
                finally:
                    fcntl.flock(lock_f, fcntl.LOCK_UN)
            return
        except (json.JSONDecodeError, OSError) as e:
            last_err = e
            time.sleep(retry_sleep)

    raise RuntimeError(
        f"save_result_locked failed after {retries} attempts for "
        f"{config_key}/{seed_key}: {last_err}"
    )
