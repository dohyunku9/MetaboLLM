"""
Download the HuggingFace `LuYuxing/MetaBench` benchmark and convert it into the
JSONL format consumed by `generate_responses.py`.

Only two subtasks are produced (per project decision):
  - metakg_mcqa : Knowledge MCQA   (format="mcqa", scored by accuracy)
  - pathbank_qa : Understanding QA  (format="long", scored by BERTScore/ROUGE/BLEU)

Each output record matches the existing pipeline schema (see
src/llm/data/instruct/utils.py:create_sample):

    {"messages": [{"role": "system", ...},
                  {"role": "user", ...},
                  {"role": "assistant", ...}],   # assistant = ground truth
     "task_name": <task>, "format": "mcqa"|"long"}

Files are written to `<out_dir>/test/<task>.jsonl`. The parent directory name
`test` makes load_eval_data() treat them as a pre-split test set and use ALL
rows (no sampling) -- see generate_responses.py:load_eval_data.

Usage:
    # both tasks (default)
    python src/llm/evaluation/prepare_metabench.py

    # only one task (used by the per-task SLURM scripts to avoid write races)
    python src/llm/evaluation/prepare_metabench.py --tasks metakg_mcqa
    python src/llm/evaluation/prepare_metabench.py --tasks pathbank_qa

Requirements:
    pip install huggingface_hub pandas
"""

import argparse
import ast
import json
from pathlib import Path
from typing import List

import pandas as pd
from huggingface_hub import hf_hub_download

# =============================================================================
# Configuration
# =============================================================================

REPO_ID = "LuYuxing/MetaBench"

# task_name -> source CSV file name in the HF dataset repo
CSV_FILES = {
    "metakg_mcqa": "Knowledge - metakg_MCQA_dataset.csv",
    "pathbank_qa": "Understanding - pathbank_QA_dataset.csv",
}

# Fixed (deterministic) system prompts. We intentionally do NOT use
# get_system_prompt()'s random.choice so that re-runs are reproducible and the
# resume hash (sample_key) stays stable across runs.
SYSTEM_PROMPT_MCQA = (
    "You are a metabolomics expert specializing in compound classification. "
    "Select ONLY from the given options. One of the options is always correct. "
    "Output only (A), (B), (C), or (D)."
)
SYSTEM_PROMPT_LONG = (
    "You are a metabolomics expert. Explain the metabolic pathway in detail, "
    "including its biological significance."
)

# Match the option labels used during training (src/llm/data/instruct/utils.py).
MCQA_LABELS = ["A", "B", "C", "D"]


# =============================================================================
# Per-task converters
# =============================================================================

def convert_mcqa(df: pd.DataFrame) -> List[dict]:
    """Convert the Knowledge MCQA CSV (columns: question, options, answer)."""
    samples = []
    for _, row in df.iterrows():
        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()

        # `options` is a python-dict string, e.g. "{'A': 'foo', 'B': 'bar', ...}".
        opts = ast.literal_eval(str(row["options"]))

        # Render options preserving the dataset's own A/B/C/D mapping (do NOT
        # shuffle -- the gold answer letter is tied to this mapping).
        lines = [f"{label}. {opts[label]}" for label in MCQA_LABELS if label in opts]
        options_text = "\n".join(lines)

        user_content = f"{question}\n\n{options_text}"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_MCQA},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": answer},
        ]
        samples.append({
            "messages": messages,
            "task_name": "metakg_mcqa",
            "format": "mcqa",
        })
    return samples


def convert_long(df: pd.DataFrame) -> List[dict]:
    """Convert the Understanding QA CSV (columns: question, answer)."""
    samples = []
    for _, row in df.iterrows():
        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_LONG},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
        samples.append({
            "messages": messages,
            "task_name": "pathbank_qa",
            "format": "long",
        })
    return samples


CONVERTERS = {
    "metakg_mcqa": convert_mcqa,
    "pathbank_qa": convert_long,
}


# =============================================================================
# Main
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare LuYuxing/MetaBench for evaluation")
    parser.add_argument(
        "--tasks", type=str, nargs="+", default=list(CSV_FILES.keys()),
        choices=list(CSV_FILES.keys()),
        help="Which subtasks to build (default: both).",
    )
    parser.add_argument(
        "--out_dir", type=str,
        default="data/llm/metabench",
        help="Output root; files are written to <out_dir>/test/<task>.jsonl",
    )
    parser.add_argument(
        "--repo_id", type=str, default=REPO_ID,
        help="HuggingFace dataset repo id",
    )
    parser.add_argument(
        "--overwrite", action="store_true", default=False,
        help="Rebuild even if the output JSONL already exists (default: skip).",
    )
    return parser


def main():
    args = build_parser().parse_args()

    test_dir = Path(args.out_dir) / "test"
    test_dir.mkdir(parents=True, exist_ok=True)

    for task in args.tasks:
        out_path = test_dir / f"{task}.jsonl"
        if out_path.exists() and not args.overwrite:
            print(f"[skip] {task}: {out_path} already exists (use --overwrite to rebuild)")
            continue

        csv_name = CSV_FILES[task]
        print(f"[download] {task}: {args.repo_id}/{csv_name}")
        csv_path = hf_hub_download(
            repo_id=args.repo_id,
            filename=csv_name,
            repo_type="dataset",
        )

        df = pd.read_csv(csv_path)
        print(f"  loaded {len(df):,} rows; columns={list(df.columns)}")

        samples = CONVERTERS[task](df)

        with open(out_path, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"  wrote {len(samples):,} samples -> {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
