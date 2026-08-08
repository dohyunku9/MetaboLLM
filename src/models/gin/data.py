"""
Data loading for the GIN metabolite-graph classification pipeline.

Loads the per-setting tensors prepared upstream and wraps individual samples
into PyG Data objects. Classification-only: node reconstruction targets are
not loaded. Shared verbatim across both cases.
"""

import json
from pathlib import Path

import torch
from torch_geometric.data import Data


def load_gnn_data(data_dir: str):
    """
    Load GNN data for one data setting.

    Every graph setting carries covariates, so they are loaded unconditionally;
    whether the model actually uses them is the --use_covariates toggle, applied
    downstream in trainer.py.
    """
    data_dir = Path(data_dir)

    print(f"\nLoading data from {data_dir}...")

    edge_index = torch.load(data_dir / 'edge_index.pt')
    node_input = torch.load(data_dir / 'node_input.pt')
    outcome = torch.load(data_dir / 'outcome.pt')
    covariates = torch.load(data_dir / 'covariates.pt')

    with open(data_dir / 'metadata.json', 'r') as f:
        metadata = json.load(f)

    print(f"✓ Loaded data:")
    print(f"  - Patients: {node_input.shape[0]}")
    print(f"  - Nodes: {node_input.shape[1]}")
    print(f"  - Edges: {edge_index.shape[1]}")
    print(f"  - Node input shape: {node_input.shape} ([patients, nodes, features])")
    print(f"  - Samples: {outcome.shape[0]}")
    print(f"  - Covariates dim: {covariates.shape[1]}")
    print(f"  - Graph type: {metadata['graph_type']}")
    print(f"  - Method: {metadata['method']}")

    return {
        'edge_index': edge_index,
        'node_input': node_input,
        'covariates': covariates,
        'outcome': outcome,
        'metadata': metadata
    }


def create_data_object(edge_index, node_input, covariates, outcome, sample_idx):
    data = Data(
        x=node_input[sample_idx].clone(),
        edge_index=edge_index.clone(),
        covariates=covariates[sample_idx].clone(),
        outcome=outcome[sample_idx].clone(),
    )
    return data
