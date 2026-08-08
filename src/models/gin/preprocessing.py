"""
Node-input preprocessing for the GIN metabolite-graph classification pipeline.

Two cases, dispatched by `--case`:

  case 1 : raw node_input = (V1, V2) 2 columns (zeros included, no diff).
           For each node (metabolite), pool its V1 and V2 values together to
           get a combined half-min, replace zeros with it, apply log2, then add
           diff = log2(V1) - log2(V2) as a 3rd column. Finally apply the
           intensity/diff dual-scaler (intensity = V1,V2 fit together;
           diff = fit alone).
  case 2 : per-node half-min replacement + natural-log transform + a single
           StandardScaler over the flattened patient vector.

All scalers are fit on `train_idx` only (no leakage) and pickled per fold.
"""

import pickle
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler


def compute_half_min_per_node(train_node_input: np.ndarray) -> np.ndarray:
    """
    train_node_input: [n_train, num_nodes, node_input_features]
    Returns half_min_per_node: [num_nodes, node_input_features]
    Per-node (metabolite) half-min computed from train data only. (case 2)
    """
    train_masked = np.where(train_node_input > 0, train_node_input, np.nan)
    per_node_min = np.nanmin(train_masked, axis=0)  # [num_nodes, features]
    half_min = per_node_min / 2

    global_half_min = np.nanmin(per_node_min) / 2 if not np.all(np.isnan(per_node_min)) else 1e-10
    half_min = np.where(np.isnan(half_min), global_half_min, half_min)
    return half_min


def apply_halfmin_log(node_input: np.ndarray, half_min_per_node: np.ndarray) -> np.ndarray:
    """
    node_input:        [num_patients, num_nodes, node_input_features]
    half_min_per_node: [num_nodes, node_input_features]
    Replace zeros with half-min, then natural-log transform. (case 2)
    """
    out = node_input.copy()
    out = np.where(out == 0, half_min_per_node[np.newaxis, :, :], out)
    return np.log(out)


def compute_combined_halfmin_per_node(train_node_input: np.ndarray) -> np.ndarray:
    """
    train_node_input: [n_train, num_nodes, 2]  (V1, V2 -- raw, zeros included)
    Returns half_min_per_node: [num_nodes]
    Unlike case 2, V1/V2 are not treated as separate columns: the V1+V2 values
    of the same node (metabolite) are pooled together, the (positive) min is
    taken, then halved. (case 1)
    """
    n_train, num_nodes, _ = train_node_input.shape
    combined = train_node_input.transpose(1, 0, 2).reshape(num_nodes, -1)  # [num_nodes, n_train*2]
    masked = np.where(combined > 0, combined, np.nan)
    per_node_min = np.nanmin(masked, axis=1)  # [num_nodes]
    half_min = per_node_min / 2

    global_half_min = np.nanmin(per_node_min) / 2 if not np.all(np.isnan(per_node_min)) else 1e-10
    half_min = np.where(np.isnan(half_min), global_half_min, half_min)
    return half_min


def apply_combined_halfmin_log2(node_input: np.ndarray, half_min_per_node: np.ndarray):
    """
    node_input:         [num_patients, num_nodes, 2]  (V1, V2 -- raw, zeros included)
    half_min_per_node:  [num_nodes]
    Replace zeros with the (per-node V1+V2 pooled) half-min, then log2 transform,
    returning log2_V1 and log2_V2 separately. (case 1)
    """
    out = node_input.copy()
    half_min_b = half_min_per_node[np.newaxis, :, np.newaxis]
    out = np.where(out == 0, half_min_b, out)
    log_out = np.log2(out)
    return log_out[..., 0], log_out[..., 1]  # log2_v1, log2_v2


def preprocess_node_input(node_input, train_idx, case, scalers_dir, fold_idx):
    """Normalize node_input according to `case`. Returns node_input_norm (torch.float32).

    case 1: raw 2-col (V1,V2) -> per-node V1+V2 pooled half-min replacement + log2
            transform + diff=log2(V1)-log2(V2) 3rd column -> intensity/diff dual-scaler
            (intensity = cols[:2] fit together; diff = col[2:] fit alone).
    case 2: half-min replacement + log transform + single StandardScaler.
    Scalers are fit on train_idx only (no leakage).
    """
    num_patients, num_nodes, node_input_features = node_input.shape

    if case == 1:
        train_node_input_np = node_input[train_idx].numpy()
        all_node_input_np = node_input.numpy()

        half_min = compute_combined_halfmin_per_node(train_node_input_np)
        log2_v1_all, log2_v2_all = apply_combined_halfmin_log2(all_node_input_np, half_min)
        diff_all = log2_v1_all - log2_v2_all
        node_input_log = np.stack([log2_v1_all, log2_v2_all, diff_all], axis=-1)  # [num_patients, num_nodes, 3]

        node_intensity_scaler = StandardScaler()
        node_diff_scaler = StandardScaler()

        train_2d = node_input_log[train_idx].reshape(-1, 3)
        node_intensity_scaler.fit(train_2d[:, :2].reshape(-1, 1))   # V1,V2 fit together
        node_diff_scaler.fit(train_2d[:, 2:].reshape(-1, 1))         # diff fit alone

        with open(scalers_dir / f'node_intensity_scaler_fold_{fold_idx}.pkl', 'wb') as f:
            pickle.dump(node_intensity_scaler, f)
        with open(scalers_dir / f'node_diff_scaler_fold_{fold_idx}.pkl', 'wb') as f:
            pickle.dump(node_diff_scaler, f)
        with open(scalers_dir / f'halfmin_fold_{fold_idx}.pkl', 'wb') as f:
            pickle.dump(half_min, f)  # save per-fold half-min for reproducibility

        all_2d = node_input_log.reshape(-1, 3)
        n_rows = all_2d.shape[0]
        intensity_norm = node_intensity_scaler.transform(all_2d[:, :2].reshape(-1, 1)).reshape(n_rows, 2)
        diff_norm = node_diff_scaler.transform(all_2d[:, 2:].reshape(-1, 1)).reshape(n_rows, 1)
        norm_2d = np.concatenate([intensity_norm, diff_norm], axis=1)
        node_input_norm = torch.tensor(
            norm_2d.reshape(num_patients, num_nodes, 3),
            dtype=torch.float32
        )

    elif case == 2:
        node_scaler = StandardScaler()
        train_node_input_np = node_input[train_idx].numpy()
        all_node_input_np = node_input.numpy()

        half_min = compute_half_min_per_node(train_node_input_np)
        all_node_preprocessed = apply_halfmin_log(all_node_input_np, half_min)

        n_train = len(train_idx)
        train_preprocessed_2d = all_node_preprocessed[train_idx].reshape(n_train, -1)
        node_scaler.fit(train_preprocessed_2d)

        with open(scalers_dir / f'node_scaler_fold_{fold_idx}.pkl', 'wb') as f:
            pickle.dump(node_scaler, f)

        all_preprocessed_2d = all_node_preprocessed.reshape(num_patients, -1)
        node_input_norm = torch.tensor(
            node_scaler.transform(all_preprocessed_2d).reshape(num_patients, num_nodes, node_input_features),
            dtype=torch.float32
        )

    else:
        raise ValueError(f"Unknown case: {case} (expected 1 or 2)")

    return node_input_norm
