"""
MLP comparison baseline: GIN with the graph (and message passing) removed.

Classifies patients from the flat H0-equivalent metabolite features (+ covariates) with a
plain multi-layer perceptron. Same seeds / splits / preprocessing / last-epoch pooled
metric as the GIN pipeline, so it isolates the value of the graph.

One --seed per invocation; results append to a per-config JSON (config_id -> seeds), matching
results/gin schema. The shell scripts sweep configs (config_0..config_23) x seeds 0..19.

Usage:
    python src/models/comparison/train_mlp.py --case 1 --data_base_dir data/graphs \
        --data_setting case1/embedding_topk_100 --n_folds 5 \
        --num_layers 3 --hidden_dim 32 --dropout 0.6 --lr 7e-4 \
        --use_covariates True --seed 0 \
        --result_save_path results/comparison/mlp/case1/mlp_c0_5fold.json \
        --result_config_id config_0
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from common.training import set_seed
from common.cli import str2bool, n_folds_type
from models.comparison.shared import (
    load_comparison_data, make_fold_splits, save_result_locked, token_feature_dim,
)
from models.comparison.dl_common import run_folds, metrics_from_pooled


class SimpleMLP(nn.Module):
    """`num_layers` x (Linear -> BatchNorm1d -> ReLU -> Dropout) then Linear -> 1 logit."""

    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(num_layers):
            layers += [
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_dim = hidden_dim
        self.hidden = nn.Sequential(*layers)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        return self.classifier(self.hidden(x)).squeeze(-1)


def build_parser():
    p = argparse.ArgumentParser(description='MLP comparison baseline (graph-agnostic)')
    p.add_argument('--case', type=int, choices=[1, 2], required=True)
    p.add_argument('--data_base_dir', type=str, default='data/graphs')
    p.add_argument('--data_setting', type=str, default='case1/embedding_topk_100',
                   help='Single graph setting; node_input is identical across settings.')
    p.add_argument('--n_folds', type=n_folds_type, default=5,
                   help='5 -> StratifiedKFold (case1); 0.8 -> 80/20 holdout (case2).')

    p.add_argument('--hidden_dim', type=int, default=32)
    p.add_argument('--num_layers', type=int, default=3)
    p.add_argument('--dropout', type=float, default=0.6)
    p.add_argument('--lr', type=float, default=7e-4)
    p.add_argument('--weight_decay', type=float, default=1e-2)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--max_grad_norm', type=float, default=1.0)
    p.add_argument('--eta_min', type=float, default=1e-6)

    p.add_argument('--use_covariates', type=str2bool, default=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', type=str, default=None)

    p.add_argument('--result_save_path', type=str, default=None)
    p.add_argument('--result_config_id', type=str, default='config_0')
    p.add_argument('--result_seed', type=int, default=None)
    return p


def main():
    args = build_parser().parse_args()
    set_seed(args.seed)

    device = torch.device(args.device) if args.device else \
        torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} | case {args.case} | setting {args.data_setting}")

    data = load_comparison_data(str(Path(args.data_base_dir) / args.data_setting))
    node_input = data['node_input']              # [P, U, C]
    covariates = data['covariates']
    outcome = data['outcome']

    U = node_input.shape[1]
    C = token_feature_dim(node_input, args.case)  # post-preprocessing dim (case1=3, case2=1)
    n_cov = covariates.shape[1] if args.use_covariates else 0
    input_dim = U * C + n_cov
    print(f"Flat input dim: {U} metabolites x {C} = {U * C} (+{n_cov} covariates) = {input_dim}")

    fold_splits = make_fold_splits(outcome, args.n_folds, args.seed)

    def model_factory():
        return SimpleMLP(input_dim, args.hidden_dim, args.num_layers, args.dropout)

    probs, labels = run_folds(
        model_factory, node_input, covariates, outcome, fold_splits, args.case,
        args.use_covariates, device,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
        batch_size=args.batch_size, max_grad_norm=args.max_grad_norm,
        eta_min=args.eta_min, seed=args.seed,
    )
    metrics = metrics_from_pooled(probs, labels)
    print(f"Pooled metrics: {metrics}")

    if args.result_save_path is not None:
        seed_val = args.result_seed if args.result_seed is not None else args.seed
        params = {
            'model': 'mlp', 'case': args.case,
            'hidden_dim': args.hidden_dim, 'num_layers': args.num_layers,
            'dropout': args.dropout, 'lr': args.lr, 'weight_decay': args.weight_decay,
            'epochs': args.epochs, 'batch_size': args.batch_size,
            'use_covariates': args.use_covariates,
        }
        save_result_locked(args.result_save_path, args.result_config_id, params,
                            f"seed_{seed_val}", metrics)
        print(f"✓ Saved to {args.result_save_path}")


if __name__ == '__main__':
    main()
