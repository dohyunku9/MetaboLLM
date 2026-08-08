"""
Unified GIN training pipeline for metabolite graph classification (classification only).

The model (GraphGIN), training loop, evaluation and result saving are shared; the two
cases differ ONLY in the input preprocessing (dispatched by --case):

  --case 1 : case1 preprocessing. raw node_input = (V1, V2) 2 columns (zeros
             included). Per-node V1+V2 pooled half-min replaces zeros, log2 transform,
             diff = log2(V1) - log2(V2) added as a 3rd column, then intensity/diff
             dual-scaler.
  --case 2 : per-node half-min replacement + natural-log transform + a single
             StandardScaler.

Usage:
    python train.py --case 1 --data_base_dir data --data_settings case1/embedding_topk_200 ...
    python train.py --case 2 --data_base_dir data --data_settings case2/embedding_topk_100 ...
"""

import re
import argparse
import torch
from sklearn.metrics import roc_auc_score
import json
from pathlib import Path

from common.training import set_seed
from common.metrics import accuracies
from common.cli import str2bool, n_folds_type
from models.gin.data import load_gnn_data
from models.gin.trainer import train_single_data_setting


def main():
    parser = argparse.ArgumentParser(
        description='Unified Graph GIN for metabolite graph classification (case1/case2 via --case)')

    parser.add_argument('--case', type=int, choices=[1, 2], required=True,
                       help='Input preprocessing case: 1=case1 (combined V1+V2 half-min + '
                            'log2 + diff + dual-scaler), 2=half-min+log+single scaler')

    parser.add_argument('--data_base_dir', type=str, default='data',
                       help='Base directory containing different GNN data settings')
    parser.add_argument('--data_settings', type=str, nargs='+',
                       default=['embedding_topk', 'embedding_mst_topk', 'random_topk', 'random_mst_topk'],
                       help='List of data settings to train on')
    parser.add_argument('--save_dir', type=str, required=True,
                       help='Directory to save model checkpoints and scalers. Outputs land in '
                            '<save_dir>/<data_setting>/scalers/, so pass a run-specific path '
                            '(e.g. results/gin/case1/models/e200_5fold) rather than a shared '
                            'root -- there is deliberately no default')
    parser.add_argument('--save_models', action='store_true',
                       help='Save per-fold model state_dict checkpoints (off by default to avoid filling home quota)')

    parser.add_argument('--hidden_dim', type=int, default=64,
                       help='Hidden dimension for GNN layers')
    parser.add_argument('--num_gnn_layers', type=int, default=2,
                       help='Number of GNN layers')
    parser.add_argument('--dropout', type=float, default=0.3,
                       help='Dropout rate')
    parser.add_argument('--readout_dim', type=int, default=64,
                       help='Output dimension for MLP readout at each level')

    parser.add_argument('--epochs', type=int, default=150,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='Weight decay for optimizer')
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                       help='Maximum gradient norm for clipping (0 to disable)')

    parser.add_argument('--use_covariates', type=str2bool, default=False,
                       help='Include clinical covariates in the model')

    parser.add_argument('--n_folds', type=n_folds_type, default=-1,
                       help='CV folds: -1=LOOCV, int>=2=StratifiedKFold, 0<float<1=holdout train ratio')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')

    parser.add_argument('--eta_min', type=float, default=1e-6,
                       help='Minimum learning rate for CosineAnnealingLR')

    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda/cpu)')

    parser.add_argument('--result_save_path', type=str, default=None,
                       help='Path to save JSON results file')
    parser.add_argument('--result_config_id', type=str, default='config_1',
                       help='Config ID key for JSON results (e.g. config_1)')
    parser.add_argument('--result_seed', type=int, default=None,
                       help='Seed value to use as key in JSON results (defaults to --seed)')

    args = parser.parse_args()

    set_seed(args.seed)

    if args.device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"\nUsing device: {device}")
    print(f"Preprocessing case: {args.case}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Total GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    final_results = {}

    for data_setting in args.data_settings:
        print(f"\n{'#'*70}")
        print(f"# Training data setting: {data_setting}")
        print(f"{'#'*70}")

        data_dir = Path(args.data_base_dir) / data_setting

        if not data_dir.exists():
            print(f"Warning: Data directory {data_dir} does not exist. Skipping...")
            continue

        data_dict = load_gnn_data(str(data_dir))

        epoch_metrics = train_single_data_setting(
            data_dict, data_setting, args, device
        )

        if args.result_save_path is not None:
            last_m = epoch_metrics[args.epochs - 1]
            all_probs_last = last_m['probs']
            all_labels_last = last_m['labels']
            try:
                auc_last = roc_auc_score(all_labels_last, all_probs_last)
            except ValueError:
                auc_last = 0.5
            acc_last = accuracies(all_labels_last, all_probs_last, adaptive=True)
            basename = data_setting.split('/')[-1]
            # Data settings are named "<graph>_topk_<num_edges>"; strip the trailing
            # _<num_edges> so the result key is the graph type (e.g. "embedding_topk").
            setting_key = re.sub(r'_\d+$', '', basename)
            final_results[setting_key] = {
                'val_accuracy': float(acc_last['accuracy']),
                'val_auc': float(auc_last),
                'val_sensitivity': float(acc_last['sensitivity']),
                'val_specificity': float(acc_last['specificity']),
            }

        del data_dict, epoch_metrics

    if args.result_save_path is not None and final_results:
        seed_val = args.result_seed if args.result_seed is not None else args.seed
        result_seed_key = f"seed_{seed_val}"
        config_id = args.result_config_id

        result_path = Path(args.result_save_path)
        result_path.parent.mkdir(parents=True, exist_ok=True)

        if result_path.exists():
            with open(result_path, 'r') as f:
                all_results = json.load(f)
        else:
            all_results = {}

        params = {
            'case': args.case,
            'hidden_dim': args.hidden_dim,
            'num_layers': args.num_gnn_layers,
            'dropout': args.dropout,
            'lr': args.lr,
            'readout_dim': args.readout_dim,
            'weight_decay': args.weight_decay,
        }

        if config_id not in all_results:
            all_results[config_id] = {'params': params, 'seeds': {}}
        all_results[config_id]['seeds'][result_seed_key] = final_results

        with open(result_path, 'w') as f:
            json.dump(all_results, f, indent=2)

        print(f"✓ Results saved to {result_path}")

    print("\n✓ Training complete!")


if __name__ == '__main__':
    main()
