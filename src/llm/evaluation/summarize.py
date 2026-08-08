"""
Summarize per-model metrics into category-level summary files.

Supports two input modes:
- single directory via --metrics_dir
- recursive load from --metrics_root (e.g., metrics/simple + metrics/prefilled)
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from llm.evaluation.utils import get_display_name, infer_variant_from_path, model_sort_key


CATEGORIES = ["mcqa_short", "long"]

SUMMARY_FILENAMES = {
    "mcqa_short": "mcqa_short_results.json",
    "long": "long_results.json",
}

# Row order for the mcqa_short / long (description) sheets. Tasks not in these
# lists (e.g. rag's description_rag/description_no_rag, metabench's
# metakg_mcqa/pathbank_qa) sort after the listed ones, alphabetically.
MCQA_TASK_ORDER = [
    "name_to_formula_mcqa",
    "name_to_formula_short",
    "formula_to_name_mcqa",
    "metabolite_to_pathway_mcqa",
    "pathway_to_metabolite_mcqa",
    "class_from_metabolite_mcqa",
    "metabolite_from_class_mcqa",
    "class_from_reaction_mcqa",
    "reaction_from_class_mcqa",
    "metabolite_reaction_mcqa",
    "reaction_enzyme_mcqa",
    "reaction_enzyme_pair_mcqa",
]

DESC_TASK_ORDER = [
    "metabolite_description",
    "pathway_description",
    "enzyme_description",
]


def _ordered(items, order: List[str]) -> List[str]:
    """`items` sorted by position in `order`; anything not listed sorts after, alphabetically."""
    items = set(items)
    listed = [t for t in order if t in items]
    unlisted = sorted(items - set(order))
    return listed + unlisted


def _load_json_files(json_files: List[Path]) -> list:
    metrics = []
    for json_file in sorted(json_files):
        with open(json_file, encoding="utf-8") as f:
            data = json.load(f)
        metrics.append(data)
    return metrics


def load_metrics_from_dir(metrics_dir: Path) -> list:
    """Load all metrics files from one directory."""
    return _load_json_files(list(metrics_dir.glob("*.json")))


def load_metrics_from_root(metrics_root: Path) -> list:
    """Recursively load metrics files from metrics root."""
    return _load_json_files(list(metrics_root.rglob("*.json")))


def _get_variant(data: Dict, fallback_path: str = "") -> str:
    variant = data.get("variant")
    if isinstance(variant, str) and variant:
        return variant
    if fallback_path:
        return infer_variant_from_path(fallback_path)
    return "unknown"


def _build_model_key(model_dir: str, variant: str) -> str:
    display_name = get_display_name(model_dir)
    return f"{display_name} [{variant}]"


def split_metrics_by_completeness(all_metrics: list, include_incomplete: bool) -> Tuple[list, list]:
    """Split metric entries into included/excluded lists."""
    included = []
    skipped = []

    for data in all_metrics:
        is_complete = data.get("is_complete", True)
        if is_complete or include_incomplete:
            included.append(data)
        else:
            skipped.append({
                "model_dir": data.get("model_dir"),
                "variant": _get_variant(data),
                "missing_tasks": data.get("missing_tasks", []),
                "reason": "incomplete",
            })

    return included, skipped


def build_summary(category: str, all_metrics: list, skipped_models: list) -> Dict:
    """
    Build a summary dict for a category from all metric files.

    Model keys are tagged with variant to avoid collisions across variants.
    """
    models = {}

    for data in all_metrics:
        model_dir = data["model_dir"]
        tasks = data.get(category, {})

        if not tasks:
            continue

        variant = _get_variant(data)
        model_key = _build_model_key(model_dir, variant)

        if model_key in models:
            print(f"  Warning: Duplicate model key '{model_key}' from {model_dir}. Overwriting.")

        models[model_key] = tasks

    ordered_keys = sorted(models, key=lambda k: model_sort_key(k.rsplit(" [", 1)[0]))
    models = {k: models[k] for k in ordered_keys}

    return {
        "generated_at": datetime.now().isoformat(),
        "models": models,
        "skipped_models": skipped_models,
    }


# =============================================================================
# Excel Export
# =============================================================================

def build_mcqa_short_df(summary: Dict) -> pd.DataFrame:
    """Build DataFrame for mcqa_short: rows=tasks, columns=models (accuracy + extraction_rate)."""
    models = summary["models"]
    rows = []

    all_tasks = _ordered({task for tasks in models.values() for task in tasks}, MCQA_TASK_ORDER)

    for task in all_tasks:
        row = {"task": task}
        for model, tasks in models.items():
            if task in tasks:
                row[f"{model}_accuracy"] = tasks[task]["accuracy"]
                row[f"{model}_extraction_rate"] = tasks[task].get(
                    "extraction_rate", tasks[task].get("format_rate")
                )
        rows.append(row)

    df = pd.DataFrame(rows).set_index("task")

    model_names = list(models.keys())
    ordered_cols = []
    for model_name in model_names:
        ordered_cols.extend([f"{model_name}_accuracy", f"{model_name}_extraction_rate"])
    df = df[[c for c in ordered_cols if c in df.columns]]

    tuples = []
    for col in df.columns:
        parts = col.rsplit("_", 1)
        tuples.append((parts[0], parts[1]))
    df.columns = pd.MultiIndex.from_tuples(tuples, names=["model", "metric"])

    return df


def build_bertscore_df(summary: Dict) -> pd.DataFrame:
    """Build DataFrame for BERTScore: rows=tasks, columns=models x (P/R/F1)."""
    models = summary["models"]
    rows = []

    all_tasks = _ordered({task for tasks in models.values() for task in tasks}, DESC_TASK_ORDER)

    for task in all_tasks:
        row = {"task": task}
        for model, tasks in models.items():
            if task in tasks:
                row[f"{model}_P"] = tasks[task]["bertscore_precision"]
                row[f"{model}_R"] = tasks[task]["bertscore_recall"]
                row[f"{model}_F1"] = tasks[task]["bertscore_f1"]
        rows.append(row)

    df = pd.DataFrame(rows).set_index("task")

    model_names = list(models.keys())
    ordered_cols = []
    for model_name in model_names:
        ordered_cols.extend([f"{model_name}_P", f"{model_name}_R", f"{model_name}_F1"])
    df = df[[c for c in ordered_cols if c in df.columns]]

    tuples = [(col.rsplit("_", 1)[0], col.rsplit("_", 1)[1]) for col in df.columns]
    df.columns = pd.MultiIndex.from_tuples(tuples, names=["model", "metric"])

    return df


def build_rouge_df(summary: Dict) -> pd.DataFrame:
    """Build DataFrame for ROUGE: rows=tasks, columns=models x metrics."""
    models = summary["models"]
    rows = []

    all_tasks = _ordered({task for tasks in models.values() for task in tasks}, DESC_TASK_ORDER)
    model_names = list(models.keys())

    rouge_metrics = [
        ("R1_P", "rouge1_precision"), ("R1_R", "rouge1_recall"), ("R1_F1", "rouge1_f1"),
        ("R2_P", "rouge2_precision"), ("R2_R", "rouge2_recall"), ("R2_F1", "rouge2_f1"),
        ("RL_P", "rougeL_precision"), ("RL_R", "rougeL_recall"), ("RL_F1", "rougeL_f1"),
    ]

    for task in all_tasks:
        row = {"task": task}
        for model, tasks in models.items():
            if task in tasks:
                for short_name, key in rouge_metrics:
                    row[f"{model}_{short_name}"] = tasks[task][key]
        rows.append(row)

    df = pd.DataFrame(rows).set_index("task")

    ordered_cols = []
    for model_name in model_names:
        for short_name, _ in rouge_metrics:
            ordered_cols.append(f"{model_name}_{short_name}")
    df = df[[c for c in ordered_cols if c in df.columns]]

    tuples = []
    for col in df.columns:
        for model_name in model_names:
            if col.startswith(model_name + "_"):
                metric = col[len(model_name) + 1:]
                tuples.append((model_name, metric))
                break
    df.columns = pd.MultiIndex.from_tuples(tuples, names=["model", "metric"])

    return df


def build_bleu_df(summary: Dict) -> pd.DataFrame:
    """Build DataFrame for BLEU: rows=tasks, columns=models x (BLEU-1, BLEU-2)."""
    models = summary["models"]
    rows = []

    all_tasks = _ordered({task for tasks in models.values() for task in tasks}, DESC_TASK_ORDER)
    model_names = list(models.keys())

    for task in all_tasks:
        row = {"task": task}
        for model, tasks in models.items():
            if task in tasks:
                row[f"{model}_BLEU-1"] = tasks[task]["bleu1"]
                row[f"{model}_BLEU-2"] = tasks[task]["bleu2"]
        rows.append(row)

    df = pd.DataFrame(rows).set_index("task")

    ordered_cols = []
    for model_name in model_names:
        ordered_cols.extend([f"{model_name}_BLEU-1", f"{model_name}_BLEU-2"])
    df = df[[c for c in ordered_cols if c in df.columns]]

    tuples = []
    for col in df.columns:
        for model_name in model_names:
            if col.startswith(model_name + "_"):
                tuples.append((model_name, col[len(model_name) + 1:]))
                break
    df.columns = pd.MultiIndex.from_tuples(tuples, names=["model", "metric"])

    return df


def save_excel(mcqa_short_summary: Dict, long_summary: Dict, output_path: Path):
    """Save all results to a single Excel file with multiple sheets."""
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        if mcqa_short_summary and mcqa_short_summary["models"]:
            build_mcqa_short_df(mcqa_short_summary).to_excel(writer, sheet_name="mcqa_short")

        if long_summary and long_summary["models"]:
            build_bertscore_df(long_summary).to_excel(writer, sheet_name="bertscore")
            build_rouge_df(long_summary).to_excel(writer, sheet_name="rouge")
            build_bleu_df(long_summary).to_excel(writer, sheet_name="bleu")

    print(f"\n  Excel saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Summarize per-model metrics into category-level summary files"
    )
    parser.add_argument(
        "--metrics_root",
        type=str,
        default="results/llm/metrics",
        help="Root directory containing variant subdirs with metrics JSON files",
    )
    parser.add_argument(
        "--metrics_dir",
        type=str,
        default=None,
        help="Single metrics directory (overrides --metrics_root when provided)",
    )
    parser.add_argument(
        "--summary_dir",
        type=str,
        default="results/llm/summary/all",
        help="Directory to write consolidated summary files",
    )
    parser.add_argument(
        "--include_incomplete",
        action="store_true",
        help="Include incomplete model metrics in summary (default: excluded)",
    )
    args = parser.parse_args()

    if args.metrics_dir:
        metrics_dir = Path(args.metrics_dir)
        if not metrics_dir.exists():
            print(f"Error: Metrics directory not found: {metrics_dir}")
            return
        print(f"Loading metrics from single directory: {metrics_dir}")
        all_metrics = load_metrics_from_dir(metrics_dir)
    else:
        metrics_root = Path(args.metrics_root)
        if not metrics_root.exists():
            print(f"Error: Metrics root directory not found: {metrics_root}")
            return
        print(f"Loading metrics recursively from root: {metrics_root}")
        all_metrics = load_metrics_from_root(metrics_root)

    if not all_metrics:
        print("No metrics files found.")
        return

    included_metrics, skipped_models = split_metrics_by_completeness(
        all_metrics=all_metrics,
        include_incomplete=args.include_incomplete,
    )

    print(f"Found {len(all_metrics)} metrics files.")
    print(f"Included in summary: {len(included_metrics)}")
    print(f"Skipped as incomplete: {len(skipped_models)}")

    summary_dir = Path(args.summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)

    summaries = {}
    for category in CATEGORIES:
        print(f"\n=== {category} ===")
        summary = build_summary(category, included_metrics, skipped_models)

        if not summary["models"]:
            print(f"  No models with {category} data, skipping.")
            summaries[category] = None
            continue

        output_path = summary_dir / SUMMARY_FILENAMES[category]
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"  Models: {list(summary['models'].keys())}")
        print(f"  JSON saved to: {output_path}")
        summaries[category] = summary

    save_excel(
        summaries.get("mcqa_short"),
        summaries.get("long"),
        summary_dir / "evaluation_results.xlsx",
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
