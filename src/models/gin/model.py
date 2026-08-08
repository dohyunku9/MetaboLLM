"""
GIN model for metabolite graph classification (classification only).

Architecture (identical across both cases):
- Encoder: GIN layers with NO pooling; every layer keeps the full node set.
- Graph classification: MLP readouts from the flattened node features at each
  scale (H_0 = original features, plus one readout after each GIN layer),
  concatenated, then a small classifier head producing a single logit.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, GraphNorm


class MLPReadout(nn.Module):
    """MLP readout that flattens all node features and projects to a fixed dim."""

    def __init__(self, num_nodes: int, node_features: int, readout_dim: int, dropout: float = 0.3):
        super(MLPReadout, self).__init__()

        self.num_nodes = num_nodes
        self.node_features = node_features
        self.input_dim = num_nodes * node_features
        self.readout_dim = readout_dim

        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, readout_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(readout_dim * 2, readout_dim)
        )

    def forward(self, x, batch):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        num_graphs = batch.max().item() + 1
        x_reshaped = x.view(num_graphs, self.num_nodes, self.node_features)
        x_flat = x_reshaped.view(num_graphs, -1)
        out = self.mlp(x_flat)
        return out


class GraphGIN(nn.Module):
    """
    Graph GIN model for metabolite graph classification (classification only).

    - Encoder: GIN layers (NO pooling); every layer operates on the full node
      set, so the node count stays constant across all levels.
    - Hidden dim scaling: hidden_dim * 2^i for layer i (doubling pattern).
    - Graph classifier: concatenated MLP readouts from H_0 (original features)
      and the node features after each GIN layer.
    """

    def __init__(
        self,
        num_nodes: int,
        node_input_dim: int = 2,
        hidden_dim: int = 64,
        num_gnn_layers: int = 2,
        clinical_dim: int = 6,
        dropout: float = 0.3,
        use_covariates: bool = True,
        readout_dim: int = 64
    ):
        super(GraphGIN, self).__init__()

        self.num_nodes = num_nodes
        self.node_input_dim = node_input_dim
        self.hidden_dim = hidden_dim
        self.num_gnn_layers = num_gnn_layers
        self.use_covariates = use_covariates
        self.dropout = dropout
        self.readout_dim = readout_dim

        # No pooling: every level keeps the full node set, so node count is constant.

        # Encoder
        self.h0_readout = MLPReadout(num_nodes, node_input_dim, readout_dim, dropout)

        self.gin_layers = nn.ModuleList()
        self.norm_layers = nn.ModuleList()
        self.layer_readouts = nn.ModuleList()

        for i in range(num_gnn_layers):
            in_dim = node_input_dim if i == 0 else hidden_dim * (2 ** (i - 1))
            out_dim = hidden_dim * (2 ** i)

            # Standard GIN internal MLP: 2-layer Linear -> ReLU -> Linear.
            gin_mlp = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim)
            )
            self.gin_layers.append(GINConv(gin_mlp, train_eps=True))
            self.norm_layers.append(GraphNorm(out_dim))
            self.layer_readouts.append(MLPReadout(num_nodes, out_dim, readout_dim, dropout))

        # Graph classifier
        total_readout_dim = readout_dim * (num_gnn_layers + 1)  # H_0 + layer1 + layer2 + ...
        classifier_input_dim = total_readout_dim + (clinical_dim if use_covariates else 0)

        self.graph_classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # Encoder path
        h0_readout = self.h0_readout(x, batch)
        readout_features = [h0_readout]

        # No pooling: edge_index and batch are constant across all layers.
        current_x = x

        for i in range(self.num_gnn_layers):
            h = self.gin_layers[i](current_x, edge_index)
            h = F.relu(h)
            h = self.norm_layers[i](h, batch)
            h = F.dropout(h, p=self.dropout, training=self.training)

            layer_readout = self.layer_readouts[i](h, batch)
            readout_features.append(layer_readout)

            current_x = h

        # Graph classification
        graph_emb = torch.cat(readout_features, dim=1)

        if self.use_covariates:
            covariates = data.covariates
            if covariates.dim() == 1:
                covariates = covariates.unsqueeze(0)
            combined = torch.cat([graph_emb, covariates], dim=1)
        else:
            combined = graph_emb

        graph_prediction = self.graph_classifier(combined)

        return graph_prediction
