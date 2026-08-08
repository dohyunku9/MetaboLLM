"""
Run MetaBench scoring across every model that has finished generation, and
emit a single ``evaluation_results.xlsx``.

Thin orchestrator over ``llm.evaluation.analyze_metabench`` (per-model metrics;
BERTScore on cuda) and ``llm.evaluation.summarize`` (metrics -> xlsx) -- the same
two-stage pattern as run_eval.py's tracks, kept separate because MetaBench's task
names and dispatch live in analyze_metabench.py rather than analyze_results.py.

Paths (under results/llm/):
  responses/metabench/  per-model generation output, written by
                        scripts/llm/eval/gen_metabench.sh
  metrics/metabench/    + summary/metabench/  (this script's output)

Usage (run from the repo root with PYTHONPATH=src; needs a GPU for BERTScore):
    python src/llm/evaluation/run_eval_metabench.py --force
    python src/llm/evaluation/run_eval_metabench.py --results_root results/llm_rerun
"""

import argparse
import subprocess
import sys
from pathlib import Path

# Repo root = .../MetaboLLM/src/llm/evaluation/run_eval_metabench.py -> parents[3]
REPO_ROOT = Path(__file__).resolve().parents[3]


def discover_models(results_dir: Path) -> list:
    """Sorted list of model subdir names that contain at least one .jsonl."""
    models = sorted(
        d.name for d in results_dir.iterdir()
        if d.is_dir() and any(d.glob("*.jsonl"))
    )
    if not models:
        sys.exit(f"[ERROR] no model dirs with jsonl under: {results_dir}")
    return models


def run(cmd: list):
    """Run a subprocess from the repo root, streaming output; abort on failure."""
    print(f"\n$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=REPO_ROOT)
    if proc.returncode != 0:
        sys.exit(f"[ERROR] command failed ({proc.returncode}): {' '.join(cmd)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_root", type=str, default="results/llm",
                        help="Root holding responses/, metrics/, summary/ "
                             "(default: results/llm).")
    parser.add_argument("--force", action="store_true",
                        help="Recompute metrics even if a metrics JSON exists.")
    args = parser.parse_args()

    results_root = (REPO_ROOT / args.results_root).resolve()
    results_dir = results_root / "responses" / "metabench"
    metrics_dir = results_root / "metrics" / "metabench"
    summary_dir = results_root / "summary" / "metabench"

    if not results_dir.exists():
        sys.exit(f"[ERROR] results dir not found: {results_dir}")

    models = discover_models(results_dir)
    print(f"MetaBench: {len(models)} model(s) -> {results_root}")

    # 1) per-model metrics (mcqa_short + long; BERTScore on cuda)
    for model in models:
        cmd = [
            sys.executable, "src/llm/evaluation/analyze_metabench.py",
            "--model", model,
            "--results_dir", str(results_dir),
            "--output_dir", str(metrics_dir),
        ]
        if args.force:
            cmd.append("--force")
        run(cmd)

    # 2) summarize -> <summary_dir>/evaluation_results.xlsx
    run([
        sys.executable, "src/llm/evaluation/summarize.py",
        "--metrics_root", str(metrics_dir),
        "--summary_dir", str(summary_dir),
    ])

    print(f"\nDone. xlsx: {summary_dir / 'evaluation_results.xlsx'}")


if __name__ == "__main__":
    main()
