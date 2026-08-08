"""
Summarize GIN classification results (console), and export a full model/graph
comparison workbook to Excel.

Console mode (--case) reads the per-seed result JSON produced by train.py and
reports, per data setting, the mean +/- std over the 20 seeds for AUC / ACC /
Sensitivity / Specificity, plus a paired t-test on AUC comparing a reference
data setting (default embedding_topk) against each of the others.

Excel mode (no --case) builds results/summary/comparison_results.xlsx with
four sheets:
  - case1       : LR, SVC, RF, XGBoost, MLP, FT-Transformer, MetaboLLM-GIN
  - case1_graph : Random, Correlation, Pathway, Reaction, MetaboLLM (GIN graph
                  construction methods)
  - case2       : same 7 models as case1, on the case2 (80/20 holdout) split
  - case2_graph : same 5 graph methods as case1_graph, on case2

Each cell is "mean ± std" over 20 seeds; the p-value column is a paired
t-test on AUC against MetaboLLM-GIN / MetaboLLM (seed-matched).

The JSON stores per-seed scalar metrics only (raw probabilities are not saved), so
these are aggregated -- the metrics were already computed by accuracies() during
training on the pooled CV / holdout predictions of each seed.

Usage:
    python summarize_gin.py --case 1 --num_edges 200
    python summarize_gin.py --case 2 --num_edges 100
    python summarize_gin.py                          # writes the Excel workbook
"""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

import matplotlib
matplotlib.use("Agg")  # headless (cluster) rendering
import matplotlib.pyplot as plt


# Fixed order; embedding_topk is the default t-test reference.
SETTINGS = ['embedding_topk', 'random_topk', 'pathway_topk', 'reaction_topk', 'correlation_topk']
METRICS = [('AUC', 'val_auc'), ('ACC', 'val_accuracy'),
           ('Sens', 'val_sensitivity'), ('Spec', 'val_specificity')]

# case -> (results subdir, filename suffix)
CASE_LAYOUT = {1: ('case1', '5fold'), 2: ('case2', 'train80')}
DEFAULT_EDGES = {1: 200, 2: 100}

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / 'results'

# Excel: display name, source model key ("ml"/"mlp"/"ft"/"gin"), label within
# the seed dict (None means the seed dict itself holds the metrics directly,
# as in mlp/ft; a string means the metrics are nested one level under that
# key, as in ml/gin).
MODEL_ROWS = [
    ('LR', 'ml', 'LR (No Penalty)'),
    ('SVC', 'ml', 'SVC (RBF)'),
    ('RF', 'ml', 'Random Forest'),
    ('XGBoost', 'ml', 'XGBoost'),
    ('MLP', 'mlp', None),
    ('FT-Transformer', 'ft', None),
    ('MetaboLLM-GIN', 'gin', 'embedding_topk'),
]
GRAPH_ROWS = [
    ('Random', 'random_topk'),
    ('Correlation', 'correlation_topk'),
    ('Pathway', 'pathway_topk'),
    ('Reaction', 'reaction_topk'),
    ('MetaboLLM', 'embedding_topk'),
]

# Pathway/Reaction graphs built without top-k truncation (results/gin/case{1,2}/full_{suffix}.json),
# merged into GRAPH_ROWS for the Excel graph sheets.
FULL_GRAPH_ROWS = [
    ('Pathway (Full)', 'pathway_topk_full'),
    ('Reaction (Full)', 'reaction_topk_full'),
]

# Display order for the graph sheets: each Full variant placed right after its base method.
GRAPH_ROWS_DISPLAY_ORDER = [
    'Random', 'Correlation', 'Pathway', 'Pathway (Full)',
    'Reaction', 'Reaction (Full)', 'MetaboLLM',
]

# RAG-adapter ablation rows (results/gin/case{1,2}/e{n}_llm_{suffix}.json), a 2x2 sweep over
# {adapter, RAG} presence. 'MetaboLLM' itself (adapter + RAG, the full proposed method) is not
# duplicated here -- it's already loaded by graph_row_arrays()/model_row_arrays() from the
# standard (non-llm) result file.
LLM_ROWS = [
    ('Base Qwen w/o RAG', 'embedding_topk_noadapter_norag'),   # no adapter, no RAG
    ('Base Qwen', 'embedding_topk_noadapter'),                  # no adapter, with RAG
    ('MetaboLLM w/o RAG', 'embedding_topk_norag'),               # adapter, no RAG
]

EDGE_COUNTS = [100, 200, 300, 400, 500]  # results/gin/case{1,2}/e{n}_{suffix}.json values on disk

# Full case1 comparison boxplot: predictive baselines, conventional graph-construction
# baselines, and LLM-derived graph variants (RAG-adapter ablation), left to right.
# 'MetaboLLM' (adapter + RAG, the full proposed method) appears once, at the far right.
FULL_COMPARISON_GROUPS = [
    ('Predictive baselines', ['LR', 'SVC', 'RF', 'XGBoost', 'MLP', 'FT-Transformer']),
    ('Conventional graph baselines',
     ['Random', 'Correlation', 'Pathway', 'Pathway (Full)', 'Reaction', 'Reaction (Full)']),
    ('LLM-derived graph variants',
     ['Base Qwen w/o RAG', 'Base Qwen', 'MetaboLLM w/o RAG', 'MetaboLLM']),
]

PROPOSED_COLOR = '#0072B2'  # blue -- MetaboLLM's fixed color, consistent across figures

# Color coding for the case1 full comparison boxplot: each of the three FULL_COMPARISON_GROUPS
# gets its own hue family (orange / green / blue) so groups are distinguishable at a glance;
# within a group, bars are shaded light-to-dark by the same hue. Blue/orange/green keeps the
# three families apart for red-green color vision deficiencies. MetaboLLM, the rightmost bar,
# keeps PROPOSED_COLOR so its identity is consistent with other figures in the paper.
BOXPLOT_COLORS = {
    # Predictive baselines: orange, light -> dark
    'LR':              '#feedde',
    'SVC':             '#fdd0a2',
    'RF':              '#fdae6b',
    'XGBoost':         '#fd8d3c',
    'MLP':             '#e6550d',
    'FT-Transformer':  '#a63603',
    # Conventional graph baselines: green, light -> dark. The ramp is evenly spaced in
    # OKLab from #74c476 to #00441b (adjacent steps 0.080-0.083 apart in OKLCH L). It
    # deliberately starts well short of white: these same colors draw the lines in
    # case1_num_edges_sensitivity.png, and anything lighter than #74c476 falls below
    # 2:1 contrast against the white plot background and stops reading as a line.
    'Random':          '#74c476',
    'Correlation':     '#5da962',
    'Pathway':         '#478e4f',
    'Pathway (Full)':  '#31743d',
    'Reaction':        '#1b5c2c',
    'Reaction (Full)': '#00441b',
    # LLM-derived graph variants: blue, light -> dark, ending at PROPOSED_COLOR
    'Base Qwen w/o RAG': '#deebf7',
    'Base Qwen':         '#9ecae1',
    'MetaboLLM w/o RAG': '#4292c6',
    'MetaboLLM':         PROPOSED_COLOR,
}

# Marker shapes for the edge-sensitivity line plot (GRAPH_ROWS series). Four of the five
# lines are shades of one green, and no green ramp can separate four lines by color alone:
# the light end is capped by the 2:1 contrast floor against the white background and the
# dark end by black, leaving the adjacent pairs well under a distinguishable colour
# difference. Shape carries the identity that color cannot.
EDGE_PLOT_MARKERS = {
    'Random':      'o',
    'Correlation': 's',
    'Pathway':     '^',
    'Reaction':    'D',
    'MetaboLLM':   'o',
}


def seed_sort_key(s):
    return int(s.split('_')[1])


def load_seeds(json_path):
    """Return (config_id, ordered_seeds, seeds) for the single config in json_path."""
    with open(json_path) as f:
        data = json.load(f)
    if 'config_1' in data:
        config_id = 'config_1'
    else:
        # fall back to the single config present (e.g. the ml results' descriptive key)
        config_id = next(iter(data))
    seeds = data[config_id]['seeds']
    ordered = sorted(seeds.keys(), key=seed_sort_key)
    return config_id, ordered, seeds


def build_metric_arrays(ordered_seeds, seeds):
    """
    Returns arrays[setting][metric_key] = np.array over seeds (aligned by seed order).
    Only seeds where the setting is present are used; warns on any misalignment.
    """
    arrays = {}
    for setting in SETTINGS:
        present = [s for s in ordered_seeds if setting in seeds[s]]
        if len(present) != len(ordered_seeds):
            missing = [s for s in ordered_seeds if setting not in seeds[s]]
            print(f"  [warn] setting '{setting}' missing in seeds: {missing}")
        arrays[setting] = {'_seeds': present}
        for _, key in METRICS:
            arrays[setting][key] = np.array([seeds[s][setting][key] for s in present], dtype=float)
    return arrays


def console_summary(args):
    num_edges = args.num_edges if args.num_edges is not None else DEFAULT_EDGES[args.case]
    subdir, suffix = CASE_LAYOUT[args.case]
    json_path = Path(args.results_dir) / subdir / f'e{num_edges}_{suffix}.json'

    if not json_path.exists():
        raise FileNotFoundError(
            f"Result file not found: {json_path}\n"
            f"(expected for case {args.case}, num_edges {num_edges})")
    if args.ref not in SETTINGS:
        raise ValueError(f"--ref must be one of {SETTINGS}, got '{args.ref}'")

    config_id, ordered_seeds, seeds = load_seeds(json_path)
    arrays = build_metric_arrays(ordered_seeds, seeds)
    n_seeds = len(ordered_seeds)

    # ---- metric summary table (mean +/- std over seeds) ----
    print(f"\n=== Summary: case {args.case} | num_edges={num_edges} | "
          f"{json_path} | config={config_id} | n_seeds={n_seeds} ===\n")
    header = f"{'data_setting':<18}" + "".join(f"{name:<18}" for name, _ in METRICS)
    print(header)
    for setting in SETTINGS:
        row = f"{setting:<18}"
        for _, key in METRICS:
            vals = arrays[setting][key]
            mean = vals.mean()
            std = vals.std(ddof=1) if len(vals) > 1 else 0.0
            row += f"{mean:.4f}±{std:.4f}   "
        print(row)

    # ---- paired t-test on AUC: ref vs each other setting ----
    print(f"\n=== Paired t-test on AUC (ref = {args.ref}, {n_seeds} seeds, two-sided) ===\n")
    ref_auc = arrays[args.ref]['val_auc']
    ref_seeds = arrays[args.ref]['_seeds']
    print(f"{'comparison':<40}{'mean_ref':<11}{'mean_other':<12}{'t_stat':<10}{'p_value':<10}")
    for setting in SETTINGS:
        if setting == args.ref:
            continue
        other_auc = arrays[setting]['val_auc']
        # pair by seed: align on the intersection of seed lists (normally identical)
        if arrays[setting]['_seeds'] != ref_seeds:
            common = [s for s in ref_seeds if s in arrays[setting]['_seeds']]
            r = np.array([seeds[s][args.ref]['val_auc'] for s in common])
            o = np.array([seeds[s][setting]['val_auc'] for s in common])
            print(f"  [warn] '{setting}' paired on {len(common)} common seeds")
        else:
            r, o = ref_auc, other_auc
        t_stat, p_value = ttest_rel(r, o)
        comp = f"{args.ref} vs {setting}"
        print(f"{comp:<40}{r.mean():<11.4f}{o.mean():<12.4f}{t_stat:<10.3f}{p_value:<10.4g}")

    print()


# ---------------------------------------------------------------------------
# Excel export: cross-model (case1/case2) and cross-graph-method
# (case1_graph/case2_graph) comparison workbook.
# ---------------------------------------------------------------------------

def excel_result_paths(case):
    """Paths to the single-config result JSON for each source, for a given case."""
    subdir, suffix = CASE_LAYOUT[case]
    gin_edges = DEFAULT_EDGES[case]
    return {
        'ml': RESULTS_DIR / 'comparison' / 'ml' / subdir / f'ml_{suffix}.json',
        'mlp': RESULTS_DIR / 'comparison' / 'mlp' / subdir / f'mlp_{suffix}.json',
        'ft': RESULTS_DIR / 'comparison' / 'ft' / subdir / f'ft_{suffix}.json',
        'gin': RESULTS_DIR / 'gin' / subdir / f'e{gin_edges}_{suffix}.json',
    }


def full_result_path(case):
    """Path to the untruncated pathway/reaction graph result JSON for a given case."""
    subdir, suffix = CASE_LAYOUT[case]
    return RESULTS_DIR / 'gin' / subdir / f'full_{suffix}.json'


def load_row_arrays(json_path, label=None):
    """
    Load one row's per-seed metric arrays from json_path.
    If label is None, the seed dict itself holds the metrics (mlp/ft).
    Otherwise the metrics are nested under seeds[seed][label] (ml/gin).
    """
    _, ordered_seeds, seeds = load_seeds(json_path)
    arr = {'_seeds': ordered_seeds}
    for _, key in METRICS:
        if label is None:
            arr[key] = np.array([seeds[s][key] for s in ordered_seeds], dtype=float)
        else:
            arr[key] = np.array([seeds[s][label][key] for s in ordered_seeds], dtype=float)
    return arr


def paired_p_value(ref_arr, row_arr):
    """Paired t-test on AUC, aligned by the intersection of seed labels."""
    if ref_arr is row_arr:
        return None
    if ref_arr['_seeds'] == row_arr['_seeds']:
        r, o = ref_arr['val_auc'], row_arr['val_auc']
    else:
        common = [s for s in ref_arr['_seeds'] if s in row_arr['_seeds']]
        ref_idx = {s: i for i, s in enumerate(ref_arr['_seeds'])}
        row_idx = {s: i for i, s in enumerate(row_arr['_seeds'])}
        r = ref_arr['val_auc'][[ref_idx[s] for s in common]]
        o = row_arr['val_auc'][[row_idx[s] for s in common]]
    _, p_value = ttest_rel(r, o)
    return p_value


def fmt_mean_std(vals):
    mean = vals.mean()
    std = vals.std(ddof=1) if len(vals) > 1 else 0.0
    return f"{mean:.4f} ± {std:.4f}"


def model_row_arrays(case):
    """name -> load_row_arrays(...) for every row in MODEL_ROWS, for a given case."""
    paths = excel_result_paths(case)
    return {name: load_row_arrays(paths[source], label) for name, source, label in MODEL_ROWS}


def graph_row_arrays(case):
    """name -> load_row_arrays(...) for every row in GRAPH_ROWS + FULL_GRAPH_ROWS, for a given case."""
    paths = excel_result_paths(case)
    arrays = {name: load_row_arrays(paths['gin'], label) for name, label in GRAPH_ROWS}
    full_path = full_result_path(case)
    for name, label in FULL_GRAPH_ROWS:
        arrays[name] = load_row_arrays(full_path, label)
    return arrays


def llm_row_arrays(case):
    """name -> load_row_arrays(...) for every row in LLM_ROWS, for a given case."""
    subdir, suffix = CASE_LAYOUT[case]
    gin_edges = DEFAULT_EDGES[case]
    llm_path = RESULTS_DIR / 'gin' / subdir / f'e{gin_edges}_llm_{suffix}.json'
    return {name: load_row_arrays(llm_path, label) for name, label in LLM_ROWS}


def edge_sensitivity_means(case):
    """name -> [mean AUC at e100, e200, e300, e400, e500] for every GRAPH_ROWS entry."""
    subdir, suffix = CASE_LAYOUT[case]
    means = {name: [] for name, _ in GRAPH_ROWS}
    for e in EDGE_COUNTS:
        json_path = RESULTS_DIR / 'gin' / subdir / f'e{e}_{suffix}.json'
        _, ordered_seeds, seeds = load_seeds(json_path)
        for name, label in GRAPH_ROWS:
            vals = np.array([seeds[s][label]['val_auc'] for s in ordered_seeds], dtype=float)
            means[name].append(vals.mean())
    return means


def build_model_sheet(case):
    """case1/case2 sheet: LR, SVC, RF, XGBoost, MLP, FT-Transformer, MetaboLLM-GIN."""
    row_arrays = model_row_arrays(case)
    ref_arr = row_arrays['MetaboLLM-GIN']

    records = []
    for name, _, _ in MODEL_ROWS:
        arr = row_arrays[name]
        p_value = paired_p_value(ref_arr, arr)
        records.append({
            'Model': name,
            'AUC': fmt_mean_std(arr['val_auc']),
            'Accuracy': fmt_mean_std(arr['val_accuracy']),
            'Sensitivity': fmt_mean_std(arr['val_sensitivity']),
            'Specificity': fmt_mean_std(arr['val_specificity']),
            'p-value': p_value,
        })
    return pd.DataFrame.from_records(records)


def build_graph_sheet(case):
    """case1_graph/case2_graph sheet: Random, Correlation, Pathway, Reaction, MetaboLLM."""
    row_arrays = graph_row_arrays(case)
    ref_arr = row_arrays['MetaboLLM']

    records = []
    for name in GRAPH_ROWS_DISPLAY_ORDER:
        arr = row_arrays[name]
        p_value = paired_p_value(ref_arr, arr)
        records.append({
            'Graph Method': name,
            'AUC': fmt_mean_std(arr['val_auc']),
            'Accuracy': fmt_mean_std(arr['val_accuracy']),
            'Sensitivity': fmt_mean_std(arr['val_sensitivity']),
            'Specificity': fmt_mean_std(arr['val_specificity']),
            'p-value': p_value,
        })
    return pd.DataFrame.from_records(records)


def build_llm_sheet(case):
    """case1_llm/case2_llm sheet: Base Qwen w/o RAG, Base Qwen, MetaboLLM w/o RAG, MetaboLLM
    (RAG-adapter ablation)."""
    row_arrays = llm_row_arrays(case)
    row_arrays['MetaboLLM'] = graph_row_arrays(case)['MetaboLLM']
    ref_arr = row_arrays['MetaboLLM']

    names = [name for name, _ in LLM_ROWS] + ['MetaboLLM']
    records = []
    for name in names:
        arr = row_arrays[name]
        p_value = paired_p_value(ref_arr, arr)
        records.append({
            'LLM Variant': name,
            'AUC': fmt_mean_std(arr['val_auc']),
            'Accuracy': fmt_mean_std(arr['val_accuracy']),
            'Sensitivity': fmt_mean_std(arr['val_sensitivity']),
            'Specificity': fmt_mean_std(arr['val_specificity']),
            'p-value': p_value,
        })
    return pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------------
# AUC boxplot (case1 full comparison): raw 20-seed AUC distribution per
# category, styled to match src/interpretation/precision_k_curve.py.
# ---------------------------------------------------------------------------

def _add_group_bracket(ax, x_start, x_end, label, y_line, y_tick_top, y_label, fontsize=22):
    """Draw an upward-facing bracket (a sideways 'U': horizontal line at the bottom with
    short vertical ticks rising toward the boxes at each end) spanning boxplot positions
    [x_start, x_end], with `label` centered underneath the line. Drawn in data coordinates,
    inside the low band of the plot reserved below the lowest whisker/outlier (see
    save_auc_boxplot's `ylim`) rather than outside the axes -- clip_on=False is only a
    safety margin in case a label runs slightly past the axis bottom.
    """
    ax.plot([x_start, x_end], [y_line, y_line], color='black', lw=1.5, clip_on=False)
    for x in (x_start, x_end):
        ax.plot([x, x], [y_line, y_tick_top], color='black', lw=1.5, clip_on=False)
    ax.text((x_start + x_end) / 2, y_label, label, ha='center', va='center',
            fontsize=fontsize, clip_on=False)


def save_auc_boxplot(names, row_arrays, out_png, figsize=(16, 9), groups=None, ylim=(0.45, 0.95)):
    """Boxplot of the 20 raw per-seed AUC values for each name in `names`
    (row_arrays[name]['val_auc']). The proposed model (MetaboLLM-GIN /
    MetaboLLM) is always colored PROPOSED_COLOR; all boxes share the same
    outline weight so color is the only distinguishing channel.

    If `groups` is given (list of (label, member_names)), a bracket + label is drawn inside
    the plot, in a band reserved at the bottom of `ylim` below the lowest whisker/outlier --
    pass a lower `ylim` (e.g. (0.35, 0.95)) if the default doesn't leave enough room.
    """
    data = [row_arrays[name]['val_auc'] for name in names]
    colors = [BOXPLOT_COLORS[name] for name in names]

    fig, ax = plt.subplots(figsize=figsize)
    bp = ax.boxplot(data, tick_labels=names, patch_artist=True, widths=0.6,
                     medianprops=dict(color='black', linewidth=1.5))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor('black')
        patch.set_linewidth(1.0)

    ax.set_ylabel('AUC', fontsize=30)
    ax.set_ylim(*ylim)
    ax.set_yticks([t for t in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9] if t >= ylim[0]])
    ax.tick_params(axis='both', labelsize=24)
    plt.setp(ax.get_xticklabels(), rotation=20, ha='right', fontsize=24)

    if groups is not None:
        y0, y1 = ylim
        # Reserve the band between ylim's floor and the lowest data point (with a small
        # gap) for the brackets, so the label text (anchored va='center') can't reach down
        # into the x-tick-label row below the axis -- pass a lower `ylim` if this band ends
        # up too thin (e.g. if a group label wraps to two lines).
        data_min = min(arr.min() for arr in data)
        top = data_min - 0.03 * (y1 - y0)
        avail = top - y0
        y_tick_top = top
        y_line = y0 + 0.75 * avail
        y_label = y0 + 0.40 * avail
        pos = 1  # matplotlib boxplot positions are 1-based
        for group_label, members in groups:
            x_start, x_end = pos - 0.4, pos + len(members) - 1 + 0.4
            _add_group_bracket(ax, x_start, x_end, group_label, y_line, y_tick_top, y_label)
            pos += len(members)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_case1_full_comparison(out_dir):
    """Write case1_full_comparison_boxplot.png into out_dir: predictive baselines,
    conventional graph baselines, and LLM-derived graph variants (RAG-adapter ablation)
    in one figure, grouped with brackets (FULL_COMPARISON_GROUPS)."""
    row_arrays = {}
    row_arrays.update(model_row_arrays(1))
    row_arrays.update(graph_row_arrays(1))
    row_arrays.update(llm_row_arrays(1))

    names = [name for _, members in FULL_COMPARISON_GROUPS for name in members]
    save_auc_boxplot(names, row_arrays, out_dir / 'case1_full_comparison_boxplot.png',
                      figsize=(32, 9), groups=FULL_COMPARISON_GROUPS, ylim=(0.35, 0.95))


def save_edge_sensitivity_plot(case, out_png):
    """Line plot of mean AUC vs. num_edges, one line per graph-construction method."""
    means = edge_sensitivity_means(case)
    fig, ax = plt.subplots(figsize=(16, 9))
    for name, _ in GRAPH_ROWS:
        ax.plot(EDGE_COUNTS, means[name], marker=EDGE_PLOT_MARKERS[name], markersize=10,
                linewidth=2, color=BOXPLOT_COLORS[name], label=name,
                markeredgecolor='white', markeredgewidth=1.5)
    ax.set_xlabel('Number of Edges', fontsize=30)
    ax.set_ylabel('AUC', fontsize=30)
    ax.set_xticks(EDGE_COUNTS)
    ax.set_ylim(0.69, 0.91)
    ax.set_yticks([0.7, 0.8, 0.9])
    ax.tick_params(axis='both', labelsize=24)
    ax.legend(fontsize=24, loc='upper right', ncol=1, columnspacing=1.0, handletextpad=0.5)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close(fig)


def export_excel(out_path):
    sheets = {
        'case1': build_model_sheet(1),
        'case1_graph': build_graph_sheet(1),
        'case1_llm': build_llm_sheet(1),
        'case2': build_model_sheet(2),
        'case2_graph': build_graph_sheet(2),
        'case2_llm': build_llm_sheet(2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    print(f"Wrote {out_path}")
    for sheet_name, df in sheets.items():
        print(f"\n=== {sheet_name} ===")
        print(df.to_string(index=False))

    plot_case1_full_comparison(out_path.parent)
    print(f"Wrote {out_path.parent / 'case1_full_comparison_boxplot.png'}")

    save_edge_sensitivity_plot(1, out_path.parent / 'case1_num_edges_sensitivity.png')
    print(f"Wrote {out_path.parent / 'case1_num_edges_sensitivity.png'}")


def main():
    parser = argparse.ArgumentParser(
        description='Summarize GIN results (console), or export the full '
                    'model/graph comparison Excel workbook if --case is omitted.')
    parser.add_argument('--case', type=int, choices=[1, 2], default=None,
                        help='If set, print the console GIN summary for this case only. '
                             'If omitted, export the 4-sheet Excel workbook instead.')
    parser.add_argument('--num_edges', type=int, default=None,
                        help='(console mode) edge count, default: 200 for case1, 100 for case2')
    parser.add_argument('--results_dir', type=str, default=str(RESULTS_DIR / 'gin'),
                        help='(console mode) base results directory (default: <repo>/results/gin)')
    parser.add_argument('--ref', type=str, default='embedding_topk',
                        help='(console mode) reference data setting for the AUC paired t-test')
    parser.add_argument('--out', type=str, default=str(RESULTS_DIR / 'summary' / 'comparison_results.xlsx'),
                        help='(excel mode) output .xlsx path')
    args = parser.parse_args()

    if args.case is not None:
        console_summary(args)
    else:
        export_excel(Path(args.out))


if __name__ == '__main__':
    main()
