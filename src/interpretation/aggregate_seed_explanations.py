#!/usr/bin/env python3
"""
Cross-seed aggregation for GNNExplainer node/edge importance.

run_explainer.py is run once per seed (results/gin/explain/case<N>/seed_<S>/),
each seed already averaging importance across its own folds/samples
(see aggregate_node_importance / aggregate_edge_importance in run_explainer.py).
This script averages those per-seed importance_mean values across seeds
(mean-of-means, mirroring the existing "average of averages" hierarchy) and
writes the result to the case-root, at exactly the path the downstream
scripts (analyze_explanations.py / pathway_enrichment.py /
precision_k_curve.py) already read:

    results/gin/explain/case<N>/gnnexplainer_node_importance.csv
    results/gin/explain/case<N>/gnnexplainer_edge_importance.csv

NOTE: in the aggregated CSVs, importance_std/importance_max describe
SEED-TO-SEED variability (std/max of each seed's own importance_mean),
not the within-seed sample-to-sample variability the single-seed CSVs
report. None of the three downstream scripts read importance_std/
importance_max, only importance_mean and the identity/annotation columns,
so this redefinition is safe.

Also writes a cross_seed_metrics_summary.json with mean +/- std (over
seeds) of the training/holdout performance metrics, mirroring
src/evaluation/summarize_gin.py's reporting style.

Usage:
    PYTHONPATH=src python src/interpretation/aggregate_seed_explanations.py \
        --case 1 --seed_start 0 --seed_end 19
    PYTHONPATH=src python src/interpretation/aggregate_seed_explanations.py \
        --case 2 --seed_start 0 --seed_end 19
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from interpretation import annotate

METRICS = ('val_auc', 'val_accuracy', 'val_sensitivity', 'val_specificity')


def discover_seed_dirs(result_dir, seed_start, seed_end):
    present, missing = {}, []
    for seed in range(seed_start, seed_end + 1):
        d = result_dir / f'seed_{seed}'
        node_csv = d / 'gnnexplainer_node_importance.csv'
        edge_csv = d / 'gnnexplainer_edge_importance.csv'
        if node_csv.exists() and edge_csv.exists():
            present[seed] = d
        else:
            missing.append(seed)
    if missing:
        print(f"[warn] missing/incomplete seed dirs: {missing}")
    if len(present) < 2:
        raise RuntimeError(
            f"Need at least 2 completed seeds to aggregate, found {len(present)} "
            f"in {result_dir} (seed_start={seed_start}, seed_end={seed_end})")
    return present


def aggregate_node_importance_across_seeds(seed_dirs, node_ann, num_nodes):
    means, maxes = [], []
    for seed, d in seed_dirs.items():
        df = pd.read_csv(d / 'gnnexplainer_node_importance.csv').set_index('node_index')
        means.append(df['importance_mean'].reindex(range(num_nodes)))
        maxes.append(df['importance_max'].reindex(range(num_nodes)))
    mean_mat = pd.concat(means, axis=1)
    max_mat = pd.concat(maxes, axis=1)

    final_mean = mean_mat.mean(axis=1)
    final_std = mean_mat.std(axis=1, ddof=1)
    final_max = max_mat.max(axis=1)

    records = []
    for node_idx in range(num_nodes):
        a = node_ann.loc[node_idx] if node_idx in node_ann.index else None
        records.append({
            'node_index': node_idx,
            'mt': a['mt'] if a is not None else None,
            'kegg': a['kegg'] if a is not None else None,
            'hmdb': a['hmdb'] if a is not None else None,
            'pubchem': a['pubchem'] if a is not None else None,
            'importance_mean': float(final_mean.loc[node_idx]),
            'importance_std': float(final_std.loc[node_idx]) if not np.isnan(final_std.loc[node_idx]) else 0.0,
            'importance_max': float(final_max.loc[node_idx]),
        })

    df = pd.DataFrame(records)
    df = df.sort_values('importance_mean', ascending=False).reset_index(drop=True)
    df.insert(0, 'rank', range(1, len(df) + 1))
    return df


def aggregate_edge_importance_across_seeds(seed_dirs, node_ann):
    per_seed = {}
    num_edges_by_seed = {}
    for seed, d in seed_dirs.items():
        df = pd.read_csv(d / 'gnnexplainer_edge_importance.csv')
        df = df.set_index(['source_node', 'target_node'])
        per_seed[seed] = df['importance_mean']
        num_edges_by_seed[seed] = df['num_edges']

    mean_mat = pd.concat(per_seed.values(), axis=1)
    final_mean = mean_mat.mean(axis=1)

    num_edges_mat = pd.concat(num_edges_by_seed.values(), axis=1)
    if not (num_edges_mat.eq(num_edges_mat.iloc[:, 0], axis=0).all(axis=None)):
        print("[warn] num_edges differs across seeds for at least one node pair "
              "(expected to be a fixed graph-topology quantity) -- using the "
              "first available seed's value.")
    final_num_edges = num_edges_mat.bfill(axis=1).iloc[:, 0]

    def ann(node_idx, field):
        return node_ann.loc[node_idx, field] if node_idx in node_ann.index else None

    records = []
    for (a, b) in final_mean.index:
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
            'importance_mean': float(final_mean.loc[(a, b)]),
            'num_edges': int(final_num_edges.loc[(a, b)]),
        })

    df = pd.DataFrame(records)
    df = df.sort_values('importance_mean', ascending=False).reset_index(drop=True)
    df.insert(0, 'rank', range(1, len(df) + 1))
    return df


def aggregate_metrics_summary(seed_dirs, case, data_setting):
    per_metric = {m: [] for m in METRICS}
    seeds_used = []
    for seed, d in sorted(seed_dirs.items()):
        metrics_path = d / 'training_metrics.json'
        if not metrics_path.exists():
            print(f"[warn] {metrics_path} missing, skipping seed {seed} in metrics summary")
            continue
        with open(metrics_path) as f:
            agg = json.load(f).get('aggregate')
        if agg is None:
            print(f"[warn] no 'aggregate' key in {metrics_path}, skipping seed {seed}")
            continue
        seeds_used.append(seed)
        for m in METRICS:
            per_metric[m].append(agg[m])

    summary = {
        'case': case, 'data_setting': data_setting,
        'seeds_used': seeds_used, 'n_seeds': len(seeds_used),
        'metrics': {},
    }
    print(f"\n=== Cross-seed metrics summary: case {case} | {data_setting} | "
          f"n_seeds={len(seeds_used)} ===\n")
    for m in METRICS:
        vals = np.array(per_metric[m], dtype=float)
        mean = float(vals.mean()) if len(vals) else float('nan')
        std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        summary['metrics'][m] = {'mean': mean, 'std': std, 'values': per_metric[m]}
        print(f"  {m:<18}{mean:.4f} +/- {std:.4f}")
    return summary


def parse_args():
    p = argparse.ArgumentParser(
        description='Average GNNExplainer node/edge importance across seeds')
    p.add_argument('--case', type=int, choices=[1, 2], required=True)
    p.add_argument('--result_dir', type=str, default=None,
                   help='Default: <repo>/results/gin/explain/case<case>')
    p.add_argument('--seed_start', type=int, default=0)
    p.add_argument('--seed_end', type=int, default=19)
    return p.parse_args()


def main():
    args = parse_args()

    if args.result_dir is None:
        repo_root = Path(__file__).resolve().parents[2]
        result_dir = repo_root / 'results' / 'gin' / 'explain' / f'case{args.case}'
    else:
        result_dir = Path(args.result_dir)

    seed_dirs = discover_seed_dirs(result_dir, args.seed_start, args.seed_end)
    print(f"Aggregating case {args.case} over {len(seed_dirs)} seeds: "
          f"{sorted(seed_dirs.keys())}")

    # data_setting / num_nodes come from any one seed's fold_splits.json
    # (data_setting) and node CSV (num_nodes == number of rows).
    sample_dir = next(iter(seed_dirs.values()))
    with open(sample_dir / 'fold_splits.json') as f:
        data_setting = json.load(f).get('data_setting')
    num_nodes = len(pd.read_csv(sample_dir / 'gnnexplainer_node_importance.csv'))

    node_ann = annotate.load_node_annotation(args.case)

    print("\nNOTE: importance_std/importance_max in this cross-seed CSV describe "
          "seed-to-seed variability of each seed's importance_mean, not "
          "within-seed sample variability (that is what the per-seed "
          "seed_<N>/gnnexplainer_*.csv files report).")

    node_df = aggregate_node_importance_across_seeds(seed_dirs, node_ann, num_nodes)
    node_out = result_dir / 'gnnexplainer_node_importance.csv'
    node_df.to_csv(node_out, index=False)
    print(f"\n--- Cross-seed Node Importance (top 20) ---")
    print(node_df.head(20).to_string(index=False))
    print(f"Saved: {node_out}")

    edge_df = aggregate_edge_importance_across_seeds(seed_dirs, node_ann)
    edge_out = result_dir / 'gnnexplainer_edge_importance.csv'
    edge_df.to_csv(edge_out, index=False)
    print(f"\n--- Cross-seed Edge Importance (top 20) ---")
    print(edge_df.head(20).to_string(index=False))
    print(f"Saved: {edge_out}")

    summary = aggregate_metrics_summary(seed_dirs, args.case, data_setting)
    summary_out = result_dir / 'cross_seed_metrics_summary.json'
    with open(summary_out, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {summary_out}")

    print("\nDONE!")


if __name__ == '__main__':
    main()
