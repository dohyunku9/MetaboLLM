"""
Merge RAG shard results into final_input_df.parquet (Stage ① -> Stage ② handoff)

generate_descriptions.py runs as an 8-way SLURM array and writes one shard per
task (rag_results_1..8.parquet). This script concatenates those shards, cleans
the LLM-generated text, and writes the single node table that graph generation
consumes as `data_path`:

    scripts/rag/run_rag.sh                  -> data/rag_results/case{N}/{version}/rag_results_{1..8}.parquet
    src/rag/build_final_input_df.py     -> data/dataset/case{N}/final_input_df.parquet
    src/graphs/run_generate.py --case N -> data/graphs/case{N}/{config}_{num_edges}/

The shard index is NOT reset on concat: row order and the original index define
the node index used everywhere downstream (see src/interpretation/annotate.py, which
maps node index back to a final_input_df row for compound annotation). Changing
the concat semantics would silently re-label every graph node.

Usage:
    python src/rag/build_final_input_df.py --case 1 --version v1
    python src/rag/build_final_input_df.py --case 2 --version v1 --output /tmp/check.parquet
"""

import argparse
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

# Number of shards written by the run_rag.sh array job.
NUM_SHARDS = 8

# Markers the LLM emits when it starts talking past the description itself
# (meta-commentary, LaTeX wrappers, leaked reasoning). Everything from the first
# match onward is dropped.
STOP_PATTERNS = [
    r"\\end\{document\}",             # \end{document}
    r"\\end\{.*?\}",                  # any \end{...} (optional, more general)
    r"\(\s*note\s*:",                 # (Note:
    r"\bnote\s*:",                    # Note:
    r"\*\*\s*end\s+of\s+response",    # **END OF RESPONSE
    r"\bend\s+of\s+response\b",
    r"\bend\s+of\s+answer\b",
    r"\bword\s*count\b",
    r"\bcorrect\s+final\s+output\b",
    r"\bfinal\s+answer\b",
    r"</think>",
    r"\n\n\n\n",
    r"-{2,}\s*end\s+output\s*-{2,}",  # --- END OUTPUT ---
    r"\bend\s+output\b",              # END OUTPUT
]

STOP_RE = re.compile("|".join(f"({p})" for p in STOP_PATTERNS),
                     flags=re.IGNORECASE | re.MULTILINE)


def truncate_at_any_stop_marker(text: str) -> str:
    """Truncate text at the first occurrence of any stop marker."""
    if not isinstance(text, str) or not text.strip():
        return text

    m = STOP_RE.search(text)
    if not m:
        return text

    return text[:m.start()].rstrip()


_TRAILING_JUNK_RE = re.compile(r"[\s\u2000-\u200F\u2028\u2029\u2060\uFEFF\uFFFD]+$")


def clean_llm_text(text: str) -> str:
    """Clean LLM-generated text by truncating at stop markers and removing trailing junk."""
    if not isinstance(text, str) or not text.strip():
        return text

    text = truncate_at_any_stop_marker(text)
    text = unicodedata.normalize("NFKC", text)
    text = _TRAILING_JUNK_RE.sub("", text)
    return text.rstrip()


def build_final_input_df(
    case: int,
    version: str,
    rag_results_dir: str = None,
    output: str = None,
    force: bool = False,
) -> pd.DataFrame:
    """
    Concatenate RAG shard results and write final_input_df.parquet.

    Args:
        case: 1 or 2.
        version: RAG results version folder (e.g. 'v1', 'norag', 'noadapter').
        rag_results_dir: Override for the shard directory. Defaults to
            data/rag_results/case{case}/{version}/.
        output: Override for the output parquet. Defaults to
            data/dataset/case{case}/final_input_df.parquet.
        force: Allow overwriting an existing output file.

    Returns:
        The merged dataframe (index preserved from the shards).
    """
    if case not in (1, 2):
        raise ValueError(f"case must be 1 or 2, got {case}")

    shard_dir = Path(rag_results_dir) if rag_results_dir \
        else Path('data/rag_results') / f'case{case}' / version
    out_path = Path(output) if output \
        else Path('data/dataset') / f'case{case}' / 'final_input_df.parquet'

    print("\n" + "=" * 70)
    print(f"Building final_input_df.parquet (case{case}, version={version})")
    print("=" * 70)
    print(f"  Shards: {shard_dir}")
    print(f"  Output: {out_path}")

    if out_path.exists() and not force:
        raise FileExistsError(
            f"{out_path} already exists. Pass --force to overwrite, or --output to "
            f"write elsewhere. (The checked-in graphs were built from the existing "
            f"file; overwriting it invalidates data/graphs/case{case}/.)"
        )

    dfs = []
    for i in range(1, NUM_SHARDS + 1):
        shard = shard_dir / f"rag_results_{i}.parquet"
        if shard.exists():
            dfs.append(pd.read_parquet(shard))
            print(f"  Loaded: rag_results_{i}.parquet")
        else:
            print(f"  MISSING: rag_results_{i}.parquet")

    if not dfs:
        raise FileNotFoundError(f"No RAG result files found in {shard_dir}")
    if len(dfs) < NUM_SHARDS:
        print(f"  WARNING: only {len(dfs)}/{NUM_SHARDS} shards present -- the node "
              f"table will be incomplete.")

    # ignore_index=False on purpose: the shard index is the node identity.
    data_result = pd.concat(dfs, ignore_index=False)

    data_result["generated_answer"] = data_result["generated_answer"].apply(truncate_at_any_stop_marker)
    data_result["generated_answer"] = data_result["generated_answer"].apply(clean_llm_text)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    data_result.to_parquet(out_path)

    print(f"\n✓ Wrote {out_path}")
    print(f"  - Rows: {len(data_result)}")
    print(f"  - Columns: {list(data_result.columns)}")
    print("=" * 70 + "\n")
    return data_result


def main():
    parser = argparse.ArgumentParser(
        description="Merge RAG shard results into final_input_df.parquet.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--case', type=int, choices=[1, 2], required=True,
                        help="Case study (1 or 2).")
    parser.add_argument('--version', default='v1',
                        help="RAG results version folder (default: v1).")
    parser.add_argument('--rag-results-dir', default=None,
                        help="Override shard directory (default: data/rag_results/case{N}/{version}/).")
    parser.add_argument('--output', default=None,
                        help="Override output parquet (default: data/dataset/case{N}/final_input_df.parquet).")
    parser.add_argument('--force', action='store_true',
                        help="Overwrite the output file if it already exists.")
    args = parser.parse_args()

    try:
        build_final_input_df(
            case=args.case,
            version=args.version,
            rag_results_dir=args.rag_results_dir,
            output=args.output,
            force=args.force,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
