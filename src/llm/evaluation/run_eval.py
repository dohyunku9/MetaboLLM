"""
Run the long/MCQA evaluation for one of the three result tracks and emit a
per-track ``evaluation_results.xlsx``.

Thin orchestrator over ``llm.evaluation.analyze_results`` (per-model metrics,
BERTScore on cuda) and ``llm.evaluation.summarize`` (metrics -> xlsx). It adds:
  - track -> (results_dir, out_dir) wiring, and
  - the ablation symlink layout (4 model dirs x 2 description stems = 8 links)
    built from the 8 ``results/llm/responses/ablation/*.jsonl`` files.

Tracks (all paths under results/llm/):
  main      responses/main      -> metrics/main      + summary/main
  rag       responses/rag       -> metrics/rag       + summary/rag
  ablation  responses/ablation  -> metrics/ablation  + summary/ablation

``--mode all`` is passed to analyze_results so the long description metrics
(BERTScore/ROUGE/BLEU) are computed, not just MCQA accuracy.

Usage (run from the repo root with PYTHONPATH=src; needs a GPU):
    python src/llm/evaluation/run_eval.py --track main --force
    python src/llm/evaluation/run_eval.py --track rag
    python src/llm/evaluation/run_eval.py --track ablation --force

--results_root scores an alternate response tree instead of results/llm:
    python src/llm/evaluation/run_eval.py --track main --results_root results/llm_rerun
"""

import argparse
import subprocess
import sys
from pathlib import Path

# Repo root = .../MetaboLLM/src/llm/evaluation/run_eval.py -> parents[3]
REPO_ROOT = Path(__file__).resolve().parents[3]

# ---------------------------------------------------------------------------
# Ablation symlink layout: <model_dir>/<stem>.jsonl -> responses/ablation/<file>.jsonl
# Fills all 4 cells (8 links). Model dir encodes (adapter?, input driver);
# the stem encodes the retrieval toggle used at generation time.
# ---------------------------------------------------------------------------
ABLATION_LINKS = {
    "Qwen3-4B-base-no_rag": {
        "description_no_rag": "structure_poor_no_rag_no_adapter",
        "description_rag": "structure_rich_no_rag_no_adapter",
    },
    "Qwen3-4B-base-rag": {
        "description_no_rag": "structure_poor_rag_no_adapter",
        "description_rag": "structure_rich_rag_no_adapter",
    },
    "Qwen3-4B-instruct-no_rag": {
        "description_no_rag": "structure_poor_no_rag_adapter",
        "description_rag": "structure_rich_no_rag_adapter",
    },
    "Qwen3-4B-instruct-rag": {
        "description_no_rag": "structure_poor_rag_adapter",
        "description_rag": "structure_rich_rag_adapter",
    },
}

TRACKS = ("main", "rag", "ablation")


def build_ablation_results(results_root: Path, track_out: Path) -> Path:
    """Create <track_out>/results/<model>/<stem>.jsonl symlinks. Returns the dir."""
    ablation_src = results_root / "responses" / "ablation"
    linked_root = track_out / "results"
    for model, stems in ABLATION_LINKS.items():
        model_dir = linked_root / model
        model_dir.mkdir(parents=True, exist_ok=True)
        for stem, src_name in stems.items():
            src = ablation_src / f"{src_name}.jsonl"
            if not src.exists():
                sys.exit(f"[ERROR] ablation file not found: {src}")
            link = model_dir / f"{stem}.jsonl"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(src.resolve())
            print(f"  {model}/{stem}.jsonl  <-  {src_name}.jsonl")
    return linked_root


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
    parser.add_argument("--track", required=True, choices=TRACKS,
                        help="Which result track to evaluate.")
    parser.add_argument("--results_root", type=str, default="results/llm",
                        help="Root holding responses/, metrics/, summary/ "
                             "(default: results/llm).")
    parser.add_argument("--force", action="store_true",
                        help="Recompute metrics even if a metrics JSON exists.")
    args = parser.parse_args()

    results_root = (REPO_ROOT / args.results_root).resolve()
    metrics_dir = results_root / "metrics" / args.track
    summary_dir = results_root / "summary" / args.track

    if args.track == "ablation":
        print("Building ablation symlink layout:")
        results_dir = build_ablation_results(results_root,
                                             results_root / "metrics" / "ablation_linked")
    else:
        results_dir = results_root / "responses" / args.track
        if not results_dir.exists():
            sys.exit(f"[ERROR] results dir not found: {results_dir}")

    models = discover_models(results_dir)
    print(f"\nTrack '{args.track}': {len(models)} model(s) -> {results_root}")

    # 1) per-model metrics (--mode all => mcqa_short + long; BERTScore on cuda)
    for model in models:
        cmd = [
            sys.executable, "src/llm/evaluation/analyze_results.py",
            "--mode", "all",
            "--results_dir", str(results_dir),
            "--output_dir", str(metrics_dir),
            "--model", model,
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
