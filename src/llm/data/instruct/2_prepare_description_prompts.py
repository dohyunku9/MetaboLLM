"""
Stage 2: Prepare prompts for metabolite description generation.

This script retrieves RAG contexts from Qdrant and generates prompts (system + user)
for both RAG and no-RAG modes. Target metabolite IDs are loaded from parquet files.

Usage:
    # Process all modes and splits (default)
    python src/llm/data/instruct/2_prepare_description_prompts.py \
        --output_dir $INSTRUCT_DATA_DIR/description/prompt

    # Process only RAG train split
    python src/llm/data/instruct/2_prepare_description_prompts.py \
        --output_dir $INSTRUCT_DATA_DIR/description/prompt \
        --rag_mode rag \
        --split train
"""

import argparse
import json
import os
import random
import sys
import time
from functools import partial
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

# Load environment variables
load_dotenv()

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.batch import BatchRAGProcessor
from rag.context import RAGContextRetriever
from rag.prompts import (
    build_no_rag_prompt,
    build_rag_prompt,
    get_random_variant,
)


# =============================================================================
# Parquet Loading Functions
# =============================================================================

def load_target_ids_from_parquet(parquet_path: Path) -> list[dict]:
    """Load target IDs from parquet file.

    Args:
        parquet_path: Path to parquet file with kegg_id, hmdb_id, pubchem_id columns

    Returns:
        List of dicts with kegg_id, hmdb_id, pubchem_id values
    """
    df = pd.read_parquet(parquet_path)
    records = []

    for _, row in df.iterrows():
        record = {
            "kegg_id": row.get("kegg_id"),
            "hmdb_id": row.get("hmdb_id"),
            "pubchem_id": row.get("pubchem_id"),
        }
        records.append(record)

    return records


def get_primary_id(row: dict) -> tuple[str, str] | None:
    """Get primary ID based on priority: kegg > hmdb > pubchem.

    For hmdb_id, if it's a list/array, use the first value (normalized format).

    Args:
        row: Dict with kegg_id, hmdb_id, pubchem_id

    Returns:
        Tuple of (id_type, id_value) or None if no valid ID found
    """
    # Priority 1: kegg_id
    kegg_id = row.get("kegg_id")
    if kegg_id is not None and pd.notna(kegg_id):
        return ("kegg_id", str(kegg_id))

    # Priority 2: hmdb_id (may be array, use first value)
    hmdb_id = row.get("hmdb_id")
    if hmdb_id is not None:
        if isinstance(hmdb_id, (list, np.ndarray)):
            if len(hmdb_id) > 0 and pd.notna(hmdb_id[0]):
                return ("hmdb_id", str(hmdb_id[0]))
        elif pd.notna(hmdb_id):
            return ("hmdb_id", str(hmdb_id))

    # Priority 3: pubchem_id
    pubchem_id = row.get("pubchem_id")
    if pubchem_id is not None and pd.notna(pubchem_id):
        return ("pubchem_id", str(pubchem_id))

    return None


# =============================================================================
# Helper Functions
# =============================================================================

def _process_single_metabolite_for_prompts(
    id_type: str,
    id_value: str,
    input_met: dict,
    bio_emb: np.ndarray,
    chem_emb: np.ndarray,
    retriever: "RAGContextRetriever",
    use_variants: bool,
    is_rag_mode: bool,
) -> dict | None:
    """Process one metabolite with precomputed embeddings (for parallel execution).

    Args:
        id_type: Type of ID (kegg_id, hmdb_id, pubchem_id)
        id_value: The ID value
        input_met: Input metabolite dict from Qdrant
        bio_emb: Precomputed biological embedding
        chem_emb: Precomputed chemical embedding
        retriever: RAGContextRetriever instance
        use_variants: Whether to use template variants
        is_rag_mode: True for RAG mode, False for no-RAG mode

    Returns:
        Sample dict with messages, or None if failed
    """
    # Select variant
    variant = get_random_variant() if use_variants else "base"

    if is_rag_mode:
        # Get full RAG context
        context = retriever.get_full_context(
            input_metabolite=input_met,
            input_bio_emb=bio_emb,
            input_chem_emb=chem_emb,
            **{id_type: id_value},  # Pass the ID for logging
        )

        if not context:
            return None

        # Build RAG prompt
        messages = build_rag_prompt(
            input_metabolite=context["input_metabolite"],
            reaction_metabolites=context["reaction_metabolites"],
            pathway_metabolites=context["pathway_metabolites"],
            variant=variant,
        )
    else:
        # No-RAG mode: only need input metabolite
        messages = build_no_rag_prompt(
            input_metabolite=input_met,
            variant=variant,
        )

    # Derive task_name from rag_mode
    task_name = "description_rag" if is_rag_mode else "description_no_rag"

    return {
        id_type: id_value,
        "rag_mode": is_rag_mode,
        "variant": variant,
        "messages": messages,
        "task_name": task_name,
        "format": "long_answer",
    }


# =============================================================================
# Main Processing
# =============================================================================

def process_parquet_file(
    parquet_path: Path,
    output_path: Path,
    retriever: "RAGContextRetriever",
    is_rag_mode: bool,
    use_variants: bool = True,
    rag_num_workers: int = 8,
    seed: int = 42,
) -> dict:
    """Process a single parquet file and generate prompts.

    Args:
        parquet_path: Path to input parquet file
        output_path: Path to output JSONL file
        retriever: RAGContextRetriever instance
        is_rag_mode: True for RAG mode, False for no-RAG mode
        use_variants: Whether to use template variants
        rag_num_workers: Number of parallel workers
        seed: Random seed

    Returns:
        Statistics dict
    """
    random.seed(seed)

    print(f"\n{'='*60}")
    print(f"Processing: {parquet_path.name}")
    print(f"RAG mode: {is_rag_mode}")
    print(f"{'='*60}")

    # Load target IDs from parquet
    print(f"Loading target IDs from {parquet_path}...")
    target_records = load_target_ids_from_parquet(parquet_path)
    print(f"Loaded {len(target_records)} records")

    stats = {
        "total_records": len(target_records),
        "valid_ids": 0,
        "found_metabolites": 0,
        "successful_prompts": 0,
        "failed_id_extraction": 0,
        "failed_metabolite_lookup": 0,
        "failed_context": 0,
    }

    # Pre-step: Extract primary IDs from parquet records
    print("[Pre-step] Extracting primary IDs from parquet...")
    id_records = []  # list of (id_type, id_value)

    for record in target_records:
        primary_id = get_primary_id(record)
        if primary_id is None:
            stats["failed_id_extraction"] += 1
            continue
        stats["valid_ids"] += 1
        id_records.append(primary_id)

    print(f"  Extracted {len(id_records)}/{len(target_records)} valid IDs")

    if not id_records:
        print("  Warning: No valid IDs found")
        return stats

    # Create BatchRAGProcessor and process function
    batch_processor = BatchRAGProcessor(
        retriever=retriever,
        num_workers=rag_num_workers,
        embedding_batch_size=32,
        verbose=True,
    )

    process_fn = partial(
        _process_single_metabolite_for_prompts,
        retriever=retriever,
        use_variants=use_variants,
        is_rag_mode=is_rag_mode,
    )

    # Run batch processing (Steps 1-3)
    results, timing = batch_processor.process_mixed_ids(
        id_records=id_records,
        process_fn=process_fn,
        show_progress=True,
    )

    # Update stats based on timing
    stats["found_metabolites"] = len(results) + stats.get("failed_context", 0)
    stats["failed_metabolite_lookup"] = stats["valid_ids"] - stats["found_metabolites"]

    # Write results to file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            stats["successful_prompts"] += 1

    stats["failed_context"] = stats["found_metabolites"] - stats["successful_prompts"]

    print(f"  Saved {stats['successful_prompts']} prompts to {output_path}")
    print(f"  Total time: {timing['total']:.2f}s "
          f"(Step1: {timing['step1']:.2f}s, Step2: {timing['step2']:.2f}s, Step3: {timing['step3']:.2f}s)")

    return stats


def prepare_prompts(
    target_ids_dir: Path,
    output_dir: Path,
    rag_mode: str = "both",
    split: str = "both",
    seed: int = 42,
    use_variants: bool = True,
    rag_num_workers: int = 8,
) -> dict:
    """
    Prepare prompts for ground truth generation.

    Args:
        target_ids_dir: Directory containing target ID parquet files
        output_dir: Output directory for JSONL files
        rag_mode: "rag", "no_rag", or "both"
        split: "train", "test", or "both"
        seed: Random seed for reproducibility
        use_variants: Whether to use template variants for diversity
        rag_num_workers: Number of parallel workers for RAG retrieval

    Returns:
        Statistics dict with counts
    """
    print("Initializing RAG context retriever...")
    retriever = RAGContextRetriever()

    # Determine which modes and splits to process
    rag_modes = ["rag", "no_rag"] if rag_mode == "both" else [rag_mode]
    splits = ["train", "test"] if split == "both" else [split]

    all_stats = {}

    for mode in rag_modes:
        for sp in splits:
            # Construct parquet filename: sft_{rag|no_rag}_{train|test}.parquet
            parquet_name = f"sft_{mode}_{sp}.parquet"
            parquet_path = target_ids_dir / parquet_name

            if not parquet_path.exists():
                print(f"Warning: {parquet_path} not found, skipping")
                continue

            # Output filename: {rag|no_rag}_{train|test}.jsonl
            output_name = f"{mode}_{sp}.jsonl"
            output_path = output_dir / output_name

            is_rag_mode = (mode == "rag")

            stats = process_parquet_file(
                parquet_path=parquet_path,
                output_path=output_path,
                retriever=retriever,
                is_rag_mode=is_rag_mode,
                use_variants=use_variants,
                rag_num_workers=rag_num_workers,
                seed=seed,
            )

            all_stats[f"{mode}_{sp}"] = stats

    return all_stats


def main():
    parser = argparse.ArgumentParser(
        description="Prepare prompts for metabolite description generation"
    )
    parser.add_argument(
        "--target_ids_dir",
        type=str,
        default=None,
        help="Directory containing target ID parquet files. "
             "Defaults to $TARGET_IDS_DIR",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for JSONL files. "
             "Defaults to $INSTRUCT_DATA_DIR/description/prompt",
    )
    parser.add_argument(
        "--rag_mode",
        type=str,
        choices=["rag", "no_rag", "both"],
        default="both",
        help="RAG mode to process (default: both)",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "test", "both"],
        default="both",
        help="Data split to process (default: both)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--use_variants",
        action="store_true",
        default=True,
        help="Use template variants for diversity (default: True)",
    )
    parser.add_argument(
        "--no_variants",
        action="store_true",
        help="Disable template variants (use base only)",
    )
    parser.add_argument(
        "--rag_num_workers",
        type=int,
        default=8,
        help="Number of parallel workers for RAG retrieval (default: 8)",
    )

    args = parser.parse_args()

    # Set LangSmith project name
    os.environ["LANGSMITH_PROJECT"] = "metabolite-prepare-description"

    # Determine target IDs directory
    if args.target_ids_dir:
        target_ids_dir = Path(args.target_ids_dir)
    else:
        target_ids_dir_env = os.getenv("TARGET_IDS_DIR")
        if not target_ids_dir_env:
            print("Error: TARGET_IDS_DIR not set and --target_ids_dir not provided")
            sys.exit(1)
        target_ids_dir = Path(target_ids_dir_env)

    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        instruct_dir = os.getenv("INSTRUCT_DATA_DIR")
        if not instruct_dir:
            print("Error: INSTRUCT_DATA_DIR not set and --output_dir not provided")
            sys.exit(1)
        output_dir = Path(instruct_dir) / "description" / "prompt"

    use_variants = not args.no_variants

    print(f"Target IDs directory: {target_ids_dir}")
    print(f"Output directory: {output_dir}")
    print(f"RAG mode: {args.rag_mode}")
    print(f"Split: {args.split}")
    print(f"Seed: {args.seed}")
    print(f"Use variants: {use_variants}")
    print(f"RAG workers: {args.rag_num_workers}")
    print()

    all_stats = prepare_prompts(
        target_ids_dir=target_ids_dir,
        output_dir=output_dir,
        rag_mode=args.rag_mode,
        split=args.split,
        seed=args.seed,
        use_variants=use_variants,
        rag_num_workers=args.rag_num_workers,
    )

    print("\n=== Statistics ===")
    for key, stats in all_stats.items():
        print(f"\n{key}:")
        for stat_key, value in stats.items():
            print(f"  {stat_key}: {value}")


if __name__ == "__main__":
    main()
