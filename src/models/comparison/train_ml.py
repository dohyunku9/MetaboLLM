"""
Traditional-ML comparison baseline (RFE -> PLS -> classifier), graph-agnostic.

Same GNN data, same seeds and same splits as the GIN pipeline (case1: 5-fold CV with
predictions pooled across folds; case2: 80/20 holdout). Per fold/split, on the deduped
unique metabolites and fit on train only:
  1. per-case H0-equivalent preprocessing (case1: log2 + diff; case2: half-min + natural
     log) via common.preprocess_flat;
  2. RFE (L2 logistic-regression estimator) -> select n_select features;
  3. PLS with n_components;
  4. optionally append ALL covariates AFTER PLS (continuous cols standardized on train);
  5. five classifiers, each inner-tuned with 5-fold GridSearchCV(scoring='roc_auc').

Only these 5 models are included: LR (No Penalty), LR (L2), SVC (RBF), XGBoost,
Random Forest. Results append to `config -> seeds -> seed -> model -> metrics`.

Usage:
    python src/models/comparison/train_ml.py --case 2 --data_base_dir data/graphs \
        --data_setting case2/embedding_topk_100 --n_folds 0.8 \
        --n_select 300 --step 0.1 --n_components 5 --use_covariates True --seed 0 \
        --result_save_path results/comparison/ml/case2/ml_train80.json --n_jobs 4
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.feature_selection import RFE
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import roc_auc_score
from sklearn.base import clone
from xgboost import XGBClassifier

from common.metrics import accuracies
from common.cli import str2bool, n_folds_type
from models.comparison.shared import (
    load_comparison_data, make_fold_splits, save_result_locked,
    preprocess_flat, scale_covariates,
)

warnings.filterwarnings('ignore')


def get_model_configs():
    """The 5 requested classifiers (grids inherited from the reference pipeline)."""
    return {
        'LR (No Penalty)': {
            'model': LogisticRegression(penalty=None, max_iter=10000, random_state=42),
            'params': {},
        },
        'LR (L2)': {
            'model': LogisticRegression(penalty='l2', max_iter=10000, random_state=42),
            'params': {'C': [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]},
        },
        'SVC (RBF)': {
            'model': SVC(kernel='rbf', probability=True, random_state=42),
            'params': {'C': [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
                       'gamma': ['scale', 'auto']},
        },
        # XGBoost: large regularization-focused RandomizedSearch (n_iter=200). Trees overfit
        # the tiny per-fold training set with the default lr=0.3 / 100 estimators, so we
        # search learning_rate / n_estimators / depth / subsampling / regularization widely.
        'XGBoost': {
            'model': XGBClassifier(objective='binary:logistic', eval_metric='logloss',
                                   random_state=42, n_jobs=1),
            'search': 'random',
            'n_iter': 200,
            'params': {
                'learning_rate': [0.005, 0.01, 0.02, 0.03, 0.05, 0.1],
                'n_estimators': [100, 200, 300, 500],
                'max_depth': [2, 3, 4],
                'min_child_weight': [1, 3, 5, 7],
                'subsample': [0.6, 0.7, 0.8, 1.0],
                'colsample_bytree': [0.6, 0.8, 1.0],
                'gamma': [0, 0.5, 1, 2],
                'reg_lambda': [1, 5, 10, 20],
                'reg_alpha': [0, 0.5, 1],
            },
        },
        'Random Forest': {
            'model': RandomForestClassifier(n_estimators=100, random_state=42),
            'params': {'max_depth': [2, 3, 4, 5, 6, 7, 8]},
        },
    }


def fit_predict_fold(X_all, y, covariates, train_idx, val_idx, args, inner_cv):
    """Run RFE->PLS->classifiers on one fold; return {model_name: proba_on_val [len(val)]}."""
    X_train, X_val = X_all[train_idx], X_all[val_idx]
    y_train = y[train_idx]

    # RFE (L2 logistic-regression estimator)
    rfe = RFE(
        estimator=LogisticRegression(penalty='l2', C=1.0, solver='lbfgs',
                                     max_iter=10000, random_state=42),
        n_features_to_select=args.n_select, step=args.step,
    )
    rfe.fit(X_train, y_train)
    X_train_rfe, X_val_rfe = X_train[:, rfe.support_], X_val[:, rfe.support_]

    # PLS
    pls = PLSRegression(n_components=args.n_components)
    pls.fit(X_train_rfe, y_train)
    X_train_f = pls.transform(X_train_rfe)
    X_val_f = pls.transform(X_val_rfe)

    # Append ALL covariates AFTER PLS (continuous cols standardized on train)
    if args.use_covariates and covariates.shape[1] > 0:
        cov_scaled = scale_covariates(covariates, train_idx)
        X_train_f = np.hstack([X_train_f, cov_scaled[train_idx]])
        X_val_f = np.hstack([X_val_f, cov_scaled[val_idx]])

    proba_per_model = {}
    for name, cfg in get_model_configs().items():
        if cfg.get('search') == 'random':
            search = RandomizedSearchCV(
                clone(cfg['model']), cfg['params'], n_iter=cfg['n_iter'], cv=inner_cv,
                scoring='roc_auc', n_jobs=args.n_jobs, random_state=42)
            search.fit(X_train_f, y_train)
            best = search.best_estimator_
        elif cfg['params']:
            gs = GridSearchCV(clone(cfg['model']), cfg['params'], cv=inner_cv,
                              scoring='roc_auc', n_jobs=args.n_jobs)
            gs.fit(X_train_f, y_train)
            best = gs.best_estimator_
        else:
            best = clone(cfg['model'])
            best.fit(X_train_f, y_train)
        proba_per_model[name] = best.predict_proba(X_val_f)[:, 1]
    return proba_per_model


def build_parser():
    p = argparse.ArgumentParser(description='Traditional-ML comparison baseline (RFE->PLS)')
    p.add_argument('--case', type=int, choices=[1, 2], required=True)
    p.add_argument('--data_base_dir', type=str, default='data/graphs')
    p.add_argument('--data_setting', type=str, default='case1/embedding_topk_100')
    p.add_argument('--n_folds', type=n_folds_type, default=5,
                   help='5 -> 5-fold CV (case1); 0.8 -> 80/20 holdout (case2).')

    p.add_argument('--n_select', type=int, default=300, help='RFE: features to select')
    p.add_argument('--step', type=float, default=0.1, help='RFE: elimination step fraction')
    p.add_argument('--n_components', type=int, default=5, help='PLS: number of components')

    p.add_argument('--use_covariates', type=str2bool, default=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n_jobs', type=int, default=4, help='n_jobs for GridSearchCV')

    p.add_argument('--result_save_path', type=str, default=None)
    p.add_argument('--result_seed', type=int, default=None)
    return p


def main():
    args = build_parser().parse_args()

    seed_val = args.result_seed if args.result_seed is not None else args.seed
    cov_tag = '_cov' if args.use_covariates else ''
    config_key = f'n{args.n_select}_s{args.step}_pls{args.n_components}{cov_tag}'
    print(f"[{config_key} | seed_{seed_val}] case {args.case} | {args.data_setting}")

    data = load_comparison_data(str(Path(args.data_base_dir) / args.data_setting))
    node_input = data['node_input']
    covariates = data['covariates']
    outcome = data['outcome']
    y = outcome.numpy().astype(int)

    fold_splits = make_fold_splits(outcome, args.n_folds, args.seed)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Pool per-model probs and labels across folds (single fold for case2 holdout).
    pooled_probs = {name: [] for name in get_model_configs()}
    pooled_labels = []
    for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):
        print(f"  fold {fold_idx + 1}/{len(fold_splits)}: "
              f"{len(train_idx)} train / {len(val_idx)} val")
        # Feature preprocessing fit on train only (identical to the DL baselines).
        X_all = preprocess_flat(node_input, train_idx, args.case)
        proba_per_model = fit_predict_fold(X_all, y, covariates, train_idx, val_idx,
                                           args, inner_cv)
        for name, proba in proba_per_model.items():
            pooled_probs[name].extend(proba.tolist())
        pooled_labels.extend(y[val_idx].tolist())

    metrics_per_model = {}
    for name in get_model_configs():
        probs = pooled_probs[name]
        try:
            auc = roc_auc_score(pooled_labels, probs)
        except ValueError:
            auc = 0.5
        acc = accuracies(pooled_labels, probs, adaptive=True)
        metrics_per_model[name] = {
            'val_auc': round(float(auc), 4),
            'val_accuracy': round(float(acc['accuracy']), 4),
            'val_sensitivity': round(float(acc['sensitivity']), 4),
            'val_specificity': round(float(acc['specificity']), 4),
        }
        print(f"  {name:<18} AUC={metrics_per_model[name]['val_auc']:.4f}")

    if args.result_save_path is not None:
        params = {
            'n_select': args.n_select, 'step': args.step,
            'n_components': args.n_components, 'use_covariates': args.use_covariates,
            'case': args.case,
        }
        save_result_locked(args.result_save_path, config_key, params,
                            f"seed_{seed_val}", metrics_per_model)
        print(f"✓ Saved to {args.result_save_path}")


if __name__ == '__main__':
    main()
