"""
Analyze token lengths of CPT dataset.

Analyzes CPT data and provides detailed statistics.
Saves results to data directory as summary_tokens.txt.

Usage:
    python src/llm/data/cpt/analyze_token_lengths.py
    python src/llm/data/cpt/analyze_token_lengths.py --data-file /path/to/cpt_data.jsonl
    python src/llm/data/cpt/analyze_token_lengths.py --model-id Qwen/Qwen3-4B-Instruct-2507
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

# =============================================================================
# Load environment variables
# =============================================================================
load_dotenv()

# =============================================================================
# Default Configuration (from .env)
# =============================================================================
DEFAULT_DATA_DIR = Path(os.getenv(
    "CPT_DATA_DIR",
    "data/llm/cpt"
))
DEFAULT_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_HF_CACHE = os.getenv(
    "HF_CACHE", str(Path(__file__).resolve().parents[4] / ".cache" / "huggingface")
)


def format_statistics(lengths: np.ndarray, name: str) -> list:
    """Format token length statistics for a dataset."""
    lines = []
    lines.append(f"\n{'=' * 70}")
    lines.append(f"{name} TOKEN LENGTH STATISTICS (n={len(lengths):,})")
    lines.append("=" * 70)

    lines.append(f"\n--- Basic Stats ---")
    lines.append(f"Min:    {lengths.min()}")
    lines.append(f"Max:    {lengths.max()}")
    lines.append(f"Mean:   {lengths.mean():.1f}")
    lines.append(f"Median: {np.median(lengths):.1f}")
    lines.append(f"Std:    {lengths.std():.1f}")

    lines.append(f"\n--- Percentiles ---")
    for p in [50, 75, 90, 95, 99, 99.9]:
        lines.append(f"P{p}:   {np.percentile(lengths, p):.0f}")

    lines.append(f"\n--- Distribution ---")
    bins = [0, 256, 512, 1024, 1536, 2048, 4096, float('inf')]
    labels = ["0-256", "256-512", "512-1024", "1024-1536", "1536-2048", "2048-4096", "4096+"]
    for i in range(len(bins) - 1):
        count = np.sum((lengths >= bins[i]) & (lengths < bins[i + 1]))
        pct = 100 * count / len(lengths)
        lines.append(f"{labels[i]:12s}: {count:6,d} ({pct:5.1f}%)")

    return lines


def format_type_statistics(lengths_by_type: dict) -> list:
    """Format statistics by sample type (compound vs pathway)."""
    lines = []
    lines.append(f"\n{'=' * 70}")
    lines.append("STATISTICS BY TYPE")
    lines.append("=" * 70)

    for sample_type in sorted(lengths_by_type.keys()):
        lengths = np.array(lengths_by_type[sample_type])
        if len(lengths) == 0:
            continue
        p95 = np.percentile(lengths, 95)
        lines.append(f"\n{sample_type}:")
        lines.append(f"  Count: {len(lengths):,}, Min: {lengths.min()}, Max: {lengths.max()}")
        lines.append(f"  Mean: {lengths.mean():.1f}, Median: {np.median(lengths):.1f}, P95: {p95:.0f}")

    return lines


def format_source_statistics(lengths_by_source: dict) -> list:
    """Format statistics by source (hmdb, pubchem, combined, pathway)."""
    lines = []
    lines.append(f"\n{'=' * 70}")
    lines.append("STATISTICS BY SOURCE")
    lines.append("=" * 70)

    for source in sorted(lengths_by_source.keys()):
        lengths = np.array(lengths_by_source[source])
        if len(lengths) == 0:
            continue
        p95 = np.percentile(lengths, 95)
        lines.append(f"\n{source}:")
        lines.append(f"  Count: {len(lengths):,}, Min: {lengths.min()}, Max: {lengths.max()}")
        lines.append(f"  Mean: {lengths.mean():.1f}, Median: {np.median(lengths):.1f}, P95: {p95:.0f}")

    return lines


def analyze_cpt_dataset(tokenizer, data_path: Path) -> tuple:
    """
    Analyze CPT dataset token lengths.

    Args:
        tokenizer: HuggingFace tokenizer
        data_path: Path to JSONL file

    Returns:
        Tuple of (all_lengths, lengths_by_type, lengths_by_source)
    """
    if not data_path.exists():
        return np.array([]), {}, {}

    all_lengths = []
    lengths_by_type = {}
    lengths_by_source = {}

    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            sample = json.loads(line)
            text = sample["text"]
            tokens = tokenizer(text, truncation=False)["input_ids"]
            length = len(tokens)

            all_lengths.append(length)

            # Track by type
            sample_type = sample.get("type", "unknown")
            if sample_type not in lengths_by_type:
                lengths_by_type[sample_type] = []
            lengths_by_type[sample_type].append(length)

            # Track by source
            source = sample.get("source", "unknown")
            if source not in lengths_by_source:
                lengths_by_source[source] = []
            lengths_by_source[source].append(length)

    return np.array(all_lengths), lengths_by_type, lengths_by_source


def main():
    parser = argparse.ArgumentParser(description="Analyze token lengths of CPT data")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(DEFAULT_DATA_DIR),
        help="Path to CPT data directory containing compound_data.jsonl and pathway_data.jsonl",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help="Model ID for tokenizer",
    )
    parser.add_argument(
        "--hf-cache",
        type=str,
        default=DEFAULT_HF_CACHE,
        help="HuggingFace cache directory",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=2048,
        help="Max sequence length for truncation analysis",
    )
    args = parser.parse_args()

    # Set environment before loading tokenizer
    os.environ["HF_HOME"] = args.hf_cache
    os.environ["HUGGINGFACE_HUB_CACHE"] = args.hf_cache
    os.environ["TRANSFORMERS_CACHE"] = args.hf_cache

    # Load tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)

    # Define file paths
    data_dir = Path(args.data_dir)
    compound_file = data_dir / "compound_data.jsonl"
    pathway_file = data_dir / "pathway_data.jsonl"
    reaction_file = data_dir / "reaction_data.jsonl"

    # Analyze each dataset separately
    compound_lengths, compound_by_type, compound_by_source = analyze_cpt_dataset(tokenizer, compound_file)
    pathway_lengths, pathway_by_type, pathway_by_source = analyze_cpt_dataset(tokenizer, pathway_file)
    reaction_lengths, reaction_by_type, reaction_by_source = analyze_cpt_dataset(tokenizer, reaction_file)

    # Combine for overall statistics
    length_arrays = [arr for arr in [compound_lengths, pathway_lengths, reaction_lengths] if len(arr) > 0]
    all_lengths = np.concatenate(length_arrays) if length_arrays else np.array([])

    if len(all_lengths) == 0:
        print("No data found to analyze.")
        return

    # Merge type and source statistics
    all_by_type = {}
    all_by_source = {}
    for by_type in [compound_by_type, pathway_by_type, reaction_by_type]:
        for t, lengths in by_type.items():
            if t in all_by_type:
                all_by_type[t].extend(lengths)
            else:
                all_by_type[t] = lengths.copy()
    for by_source in [compound_by_source, pathway_by_source, reaction_by_source]:
        for s, lengths in by_source.items():
            if s in all_by_source:
                all_by_source[s].extend(lengths)
            else:
                all_by_source[s] = lengths.copy()

    # Build output
    lines = []
    lines.append("=" * 70)
    lines.append("CPT TOKEN LENGTH ANALYSIS")
    lines.append("=" * 70)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Model: {args.model_id}")
    lines.append(f"Data dir: {args.data_dir}")
    lines.append(f"HF cache: {args.hf_cache}")
    lines.append(f"Vocab size: {tokenizer.vocab_size}")
    lines.append("")
    lines.append(f"Compound samples: {len(compound_lengths):,}")
    lines.append(f"Pathway samples: {len(pathway_lengths):,}")
    lines.append(f"Reaction samples: {len(reaction_lengths):,}")
    lines.append(f"Total samples: {len(all_lengths):,}")

    # Compound statistics
    if len(compound_lengths) > 0:
        lines.extend(format_statistics(compound_lengths, "COMPOUND DATA"))
        lines.extend(format_source_statistics(compound_by_source))

    # Pathway statistics
    if len(pathway_lengths) > 0:
        lines.extend(format_statistics(pathway_lengths, "PATHWAY DATA"))

    # Reaction statistics
    if len(reaction_lengths) > 0:
        lines.extend(format_statistics(reaction_lengths, "REACTION DATA"))
        lines.extend(format_source_statistics(reaction_by_source))

    # Combined statistics
    lines.extend(format_statistics(all_lengths, "COMBINED (ALL DATA)"))
    lines.extend(format_type_statistics(all_by_type))
    lines.extend(format_source_statistics(all_by_source))

    # Summary and recommendations
    lines.append(f"\n{'=' * 70}")
    lines.append("SUMMARY & RECOMMENDATIONS")
    lines.append("=" * 70)

    max_seq_length = args.max_seq_length
    lines.append(f"\nMax sequence length (from args): {max_seq_length}")

    # Compound truncation
    if len(compound_lengths) > 0:
        compound_truncated = np.sum(compound_lengths > max_seq_length)
        lines.append(f"\nCompound samples exceeding max_seq_length ({max_seq_length}):")
        lines.append(f"  {compound_truncated:,} / {len(compound_lengths):,} ({100*compound_truncated/len(compound_lengths):.2f}%)")

    # Pathway truncation
    if len(pathway_lengths) > 0:
        pathway_truncated = np.sum(pathway_lengths > max_seq_length)
        lines.append(f"\nPathway samples exceeding max_seq_length ({max_seq_length}):")
        lines.append(f"  {pathway_truncated:,} / {len(pathway_lengths):,} ({100*pathway_truncated/len(pathway_lengths):.2f}%)")

    # Reaction truncation
    if len(reaction_lengths) > 0:
        reaction_truncated = np.sum(reaction_lengths > max_seq_length)
        lines.append(f"\nReaction samples exceeding max_seq_length ({max_seq_length}):")
        lines.append(f"  {reaction_truncated:,} / {len(reaction_lengths):,} ({100*reaction_truncated/len(reaction_lengths):.2f}%)")

    # Combined truncation
    truncated = np.sum(all_lengths > max_seq_length)
    lines.append(f"\nTotal samples exceeding max_seq_length ({max_seq_length}):")
    lines.append(f"  {truncated:,} / {len(all_lengths):,} ({100*truncated/len(all_lengths):.2f}%)")

    p95 = np.percentile(all_lengths, 95)
    p99 = np.percentile(all_lengths, 99)
    lines.append(f"\n--- Recommendation (based on combined data) ---")
    lines.append(f"P95: {p95:.0f}")
    lines.append(f"P99: {p99:.0f}")

    if max_seq_length < p95:
        lines.append(f"\nWARNING: Current max_seq_length ({max_seq_length}) is below P95 ({p95:.0f})")
        lines.append(f"Consider increasing to at least {int(p95)}")
    elif max_seq_length < p99:
        lines.append(f"\nINFO: Current max_seq_length ({max_seq_length}) covers P95 but not P99 ({p99:.0f})")
    else:
        lines.append(f"\nOK: Current max_seq_length ({max_seq_length}) covers P99 ({p99:.0f})")

    # Save to file
    output_path = data_dir / "summary_tokens.txt"
    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Summary saved to: {output_path}")


if __name__ == "__main__":
    main()
