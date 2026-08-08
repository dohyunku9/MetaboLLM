"""
Download the knowledge base and the training corpora from the Hugging Face Hub.

None of it ships with this repository, so this is the first step of a fresh
clone. The files are materialized on disk (rather than loaded through
`datasets.load_dataset`) because the downstream loaders read them as files and
take each task name from its filename:

    MetaboLLM/MetaboLLM-Benchmark
      db/*.parquet                         -> $METABOLITE_DB_DIR  (data/metabolite_db, 4 files)
      cpt/*.jsonl                          -> $CPT_DATA_DIR       (data/llm/cpt, 3 files)
      sft/<Category>/<split>/*.jsonl       -> $INSTRUCT_DATA_DIR  (data/llm/instruct, 34 files)

`db/` is the harmonized knowledge base (compounds, pathways, reactions, enzymes)
that graph construction and the interpretation stage read; `cpt/` and `sft/` are
the corpora generated from it. The Hub's `sft/` maps to `data/llm/instruct/`.

Usage (from the repo root):
    python src/llm/data/fetch_data.py                     # everything
    python src/llm/data/fetch_data.py --subset db         # knowledge base only
    python src/llm/data/fetch_data.py --overwrite         # re-download in place
"""

import argparse
import os
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "MetaboLLM/MetaboLLM-Benchmark"

# Hub subdirectory -> (destination env var, default destination, file glob, expected count)
SUBSETS = {
    "db": ("METABOLITE_DB_DIR", "data/metabolite_db", "*.parquet", 4),
    "cpt": ("CPT_DATA_DIR", "data/llm/cpt", "*.jsonl", 3),
    "sft": ("INSTRUCT_DATA_DIR", "data/llm/instruct", "*.jsonl", 34),
}


def count_files(path: Path, pattern: str) -> int:
    return len(list(path.rglob(pattern))) if path.is_dir() else 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo_id", type=str, default=REPO_ID,
                        help=f"Hub dataset repo id (default: {REPO_ID})")
    parser.add_argument("--subset", choices=["all", "db", "cpt", "sft"], default="all",
                        help="Which part to fetch (default: all)")
    parser.add_argument("--db_dir", type=str, default=None,
                        help="Destination for db/ (default: $METABOLITE_DB_DIR or data/metabolite_db)")
    parser.add_argument("--cpt_dir", type=str, default=None,
                        help="Destination for cpt/ (default: $CPT_DATA_DIR or data/llm/cpt)")
    parser.add_argument("--instruct_dir", type=str, default=None,
                        help="Destination for sft/ (default: $INSTRUCT_DATA_DIR or data/llm/instruct)")
    parser.add_argument("--revision", type=str, default="main",
                        help="Branch, tag, or commit to pin (default: main)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-download even if the destination is already complete")
    return parser


def main():
    args = build_parser().parse_args()

    overrides = {"db": args.db_dir, "cpt": args.cpt_dir, "sft": args.instruct_dir}
    wanted = list(SUBSETS) if args.subset == "all" else [args.subset]

    targets = {}
    for name in wanted:
        env_var, default, pattern, expected = SUBSETS[name]
        dest = Path(overrides[name] or os.getenv(env_var, default))
        if count_files(dest, pattern) == expected and not args.overwrite:
            print(f"[skip] {name}: {dest} already has {expected} files (use --overwrite to refetch)")
            continue
        targets[name] = (dest, pattern, expected)

    if not targets:
        print("Nothing to do.")
        return

    patterns = [f"{name}/**" for name in targets]
    print(f"[download] {args.repo_id}@{args.revision}: {', '.join(sorted(targets))}")
    snapshot = Path(snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        revision=args.revision,
        allow_patterns=patterns,
    ))

    for name, (dest, pattern, expected) in targets.items():
        src = snapshot / name
        if not src.is_dir():
            raise SystemExit(f"[error] {args.repo_id} has no '{name}/' directory")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dest, dirs_exist_ok=True)
        found = count_files(dest, pattern)
        status = "ok" if found == expected else f"WARNING: expected {expected}"
        print(f"  {name}/ -> {dest}  ({found} files, {status})")

    print("Done.")


if __name__ == "__main__":
    main()
