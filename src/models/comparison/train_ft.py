"""
FT-Transformer comparison baseline (simplified).

A lightweight feature-tokenizer transformer over the flat H0-equivalent metabolite
features (+ covariates). Each metabolite becomes ONE token (a shared linear projection of
its C-dim per-node feature vector, plus a learnable per-metabolite embedding); a learnable
[CLS] token is read out, covariates are concatenated to the CLS vector, and an MLP head
produces a single logit. Deliberately shallow (1-2 layers, few heads, small d_model).

Shares the engine, splits, preprocessing and last-epoch pooled metric with train_mlp.py.
The model accepts the same flat input `[B, U*C + n_cov]` as the MLP engine and reshapes the
metabolite portion into tokens internally.

Usage:
    python src/models/comparison/train_ft.py --case 2 --data_base_dir data/graphs \
        --data_setting case2/embedding_topk_100 --n_folds 0.8 \
        --d_model 32 --num_layers 1 --num_heads 4 --dropout 0.5 --lr 5e-4 \
        --use_covariates True --seed 0 \
        --result_save_path results/comparison/ft/case2/ft_c0_train80.json \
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


class SimpleFTTransformer(nn.Module):
    """Simplified FT-Transformer: per-metabolite tokens + [CLS] readout + covariate head.

    Input is the flat `[B, U*C + n_cov]` vector shared with the MLP engine:
      * first `U*C` entries reshape to `U` tokens of dim `C`,
      * trailing `n_cov` entries are the (already standardized) covariates.
    """

    def __init__(self, num_tokens, token_dim, n_cov, d_model, num_layers, num_heads,
                 dropout, head_hidden=64):
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.n_cov = n_cov
        self.d_model = d_model

        self.tokenizer = nn.Linear(token_dim, d_model)          # shared across metabolites
        self.feature_embedding = nn.Parameter(torch.zeros(num_tokens, d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.feature_embedding, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        self.head = nn.Sequential(
            nn.Linear(d_model + n_cov, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, x):
        B = x.shape[0]
        metab = x[:, :self.num_tokens * self.token_dim].reshape(B, self.num_tokens, self.token_dim)
        cov = x[:, self.num_tokens * self.token_dim:]

        tokens = self.tokenizer(metab) + self.feature_embedding.unsqueeze(0)  # [B, U, d]
        cls = self.cls_token.expand(B, -1, -1)                                # [B, 1, d]
        seq = torch.cat([cls, tokens], dim=1)                                 # [B, U+1, d]
        seq = self.encoder(seq)
        cls_out = self.norm(seq[:, 0])                                        # [B, d]

        h = torch.cat([cls_out, cov], dim=1) if self.n_cov > 0 else cls_out
        return self.head(h).squeeze(-1)


def build_parser():
    p = argparse.ArgumentParser(description='FT-Transformer comparison baseline (simplified)')
    p.add_argument('--case', type=int, choices=[1, 2], required=True)
    p.add_argument('--data_base_dir', type=str, default='data/graphs')
    p.add_argument('--data_setting', type=str, default='case1/embedding_topk_100')
    p.add_argument('--n_folds', type=n_folds_type, default=5)

    p.add_argument('--d_model', type=int, default=32)
    p.add_argument('--num_layers', type=int, default=1)
    p.add_argument('--num_heads', type=int, default=4)
    p.add_argument('--dropout', type=float, default=0.5)
    p.add_argument('--lr', type=float, default=5e-4)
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
    # Transformer attention has no deterministic CUDA kernel; relax to warn-only so the
    # run does not crash while keeping everything else deterministic.
    torch.use_deterministic_algorithms(True, warn_only=True)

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
    print(f"Tokens: {U} metabolites x {C} feat/token (+{n_cov} covariates)")

    fold_splits = make_fold_splits(outcome, args.n_folds, args.seed)

    def model_factory():
        return SimpleFTTransformer(
            num_tokens=U, token_dim=C, n_cov=n_cov, d_model=args.d_model,
            num_layers=args.num_layers, num_heads=args.num_heads, dropout=args.dropout,
        )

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
            'model': 'ft', 'case': args.case,
            'd_model': args.d_model, 'num_layers': args.num_layers,
            'num_heads': args.num_heads, 'dropout': args.dropout, 'lr': args.lr,
            'weight_decay': args.weight_decay, 'epochs': args.epochs,
            'batch_size': args.batch_size, 'use_covariates': args.use_covariates,
        }
        save_result_locked(args.result_save_path, args.result_config_id, params,
                            f"seed_{seed_val}", metrics)
        print(f"✓ Saved to {args.result_save_path}")


if __name__ == '__main__':
    main()
