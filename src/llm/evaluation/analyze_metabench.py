"""
Score MetaBench evaluation outputs for a single model.

Reuses the existing metric implementations from analyze_results.py:
  - metakg_mcqa -> analyze_mcqa        (accuracy + extraction rate)
  - pathbank_qa -> analyze_pathbank_qa (BERTScore / ROUGE / BLEU, uses GPU)

MetaBench task names are not in analyze_results.py's hardcoded task lists, so we
dispatch by an explicit map here instead of get_task_type().

pathbank_qa's source dataset (data/llm/metabench/test/pathbank_qa.jsonl) has 1264
rows but only 1195 distinct inputs -- 69 rows share an input with a different
ground_truth (the same pathway question has multiple valid reference
descriptions). Generation resume keys samples by input only
(generate_responses.sample_key), so a model's raw output file only ever has one
row per unique input (1195-1264 rows depending on how many resumes it went
through) -- it never contains duplicate-input rows, even though those are
distinct, validly-scoreable samples. Since generation is deterministic
(temperature=0), the single generated response for a given input is correct for
every ground_truth variant of that input, so analyze_pathbank_qa reconstructs
the full 1264-row scoring set by joining the model's per-input responses back
onto the original (duplicates included) source file, instead of scoring
whatever subset happens to be in the model's own output file.

Writes ONE combined metrics JSON per model, in the same schema as
analyze_results.py's output ("mcqa_short" / "long" keyed by task name), so that
the existing summarize.py can aggregate across models into an
evaluation_results.xlsx without any changes. This is run once, after every
model's generation job has finished -- see
src/llm/evaluation/run_eval_metabench.py.

Usage:
    # by checkpoint path (model name is derived from the directory name)
    python src/llm/evaluation/analyze_metabench.py \
        --checkpoint_path /.../qwen3-instruct-20260211-185854-... --force

    # or point at the results subdirectory name directly
    python src/llm/evaluation/analyze_metabench.py --model <dir_name> --force

Requirements:
    pip install bert-score rouge-score nltk   (same as analyze_results.py)
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict

# Importing these also sets up HF cache + downloads bert_score/nltk deps
# (analyze_results.py does this at import time).
from llm.evaluation.analyze_results import analyze_mcqa, analyze_long_answer, score_long_answer
from llm.evaluation.generate_responses import sample_key
from llm.evaluation.utils import infer_variant_from_path, strip_thinking

# task_name -> ("mcqa" | "long")
TASK_TYPE = {
    "metakg_mcqa": "mcqa",
    "pathbank_qa": "long",
}

# pathbank_qa's original (duplicate-input-included) source file; see module
# docstring. Matches prepare_metabench.py's default --out_dir.
PATHBANK_QA_SOURCE = Path("data/llm/metabench/test/pathbank_qa.jsonl")


def analyze_pathbank_qa(jsonl_path: Path, source_path: Path = PATHBANK_QA_SOURCE) -> Dict:
    """
    Score pathbank_qa against the full (duplicate-input-included) source set.

    `jsonl_path` (the model's generation output) has one response per unique
    input; `source_path` has every original row, including duplicate-input
    rows with a different ground_truth each. Joins the two on sample_key so
    every original row gets scored, reusing the single generated response for
    each of its input's ground_truth variants.
    """
    responses_by_key = {}
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            responses_by_key[sample_key(data)] = strip_thinking(data["llm_response"])

    gts = []
    responses = []
    missing = 0
    with open(source_path, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            key = sample_key(data)
            if key not in responses_by_key:
                missing += 1
                continue
            ground_truth = next(
                msg["content"] for msg in reversed(data["messages"]) if msg["role"] == "assistant"
            )
            gts.append(ground_truth)
            responses.append(responses_by_key[key])

    if missing:
        print(f"  Warning: {missing} source row(s) have no matching generated response, skipped")

    return score_long_answer(gts, responses)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score MetaBench outputs for one model")
    parser.add_argument(
        "--checkpoint_path", type=str, default=None,
        help="LoRA checkpoint path; model dir name is its basename.",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Results subdirectory name (overrides --checkpoint_path derivation).",
    )
    parser.add_argument(
        "--results_dir", type=str,
        default="results/llm/responses/metabench",
        help="Directory containing per-model result subdirectories.",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="results/llm/metrics/metabench",
        help="Directory to write the per-model metrics JSON.",
    )
    parser.add_argument(
        "--tasks", type=str, nargs="+", default=list(TASK_TYPE.keys()),
        choices=list(TASK_TYPE.keys()),
        help="Which subtasks to score (default: both).",
    )
    parser.add_argument(
        "--force", action="store_true", default=False,
        help="Re-score even if the metrics file already exists.",
    )
    return parser


def main():
    args = build_parser().parse_args()

    model_name = args.model
    if model_name is None:
        if not args.checkpoint_path:
            raise SystemExit("Provide either --model or --checkpoint_path.")
        model_name = Path(args.checkpoint_path).name

    results_dir = Path(args.results_dir)
    model_dir = results_dir / model_name
    if not model_dir.exists():
        raise SystemExit(f"Results directory not found: {model_dir}")

    output_dir = Path(args.output_dir)
    output_path = output_dir / f"{model_name}.json"
    if output_path.exists() and not args.force:
        print(f"Skipping {model_name}: metrics already exist at {output_path} (use --force)")
        return

    expected_tasks = sorted(TASK_TYPE.keys())
    found_tasks = sorted(
        p.stem for p in model_dir.glob("*.jsonl") if p.stem in TASK_TYPE
    )
    missing_tasks = sorted(t for t in expected_tasks if t not in set(found_tasks))
    is_complete = len(missing_tasks) == 0

    print("=" * 60)
    print(f"Scoring MetaBench for: {model_name}")
    print(f"Results dir: {model_dir}")
    print("=" * 60)

    if missing_tasks:
        print(f"Warning: missing task output(s): {', '.join(missing_tasks)}")

    mcqa_short_results = {}
    long_results = {}

    for task in found_tasks:
        if task not in args.tasks:
            continue
        jsonl_path = model_dir / f"{task}.jsonl"
        task_type = TASK_TYPE[task]
        print(f"\n[{task_type}] {task}")
        if task_type == "mcqa":
            metrics = analyze_mcqa(jsonl_path)
            mcqa_short_results[task] = metrics
        elif task == "pathbank_qa":
            metrics = analyze_pathbank_qa(jsonl_path)
            long_results[task] = metrics
        else:
            metrics = analyze_long_answer(jsonl_path)
            long_results[task] = metrics
        print(f"  metrics: {metrics}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output = {
        "generated_at": datetime.now().isoformat(),
        "model_dir": model_name,
        "variant": infer_variant_from_path(str(results_dir)),
        "mode": "all",
        "is_complete": is_complete,
        "expected_tasks": expected_tasks,
        "found_tasks": found_tasks,
        "missing_tasks": missing_tasks,
        "mcqa_short": mcqa_short_results,
        "long": long_results,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nMetrics saved to: {output_path}")


if __name__ == "__main__":
    main()
