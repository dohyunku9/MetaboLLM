"""
Stage 3: Generate metabolite description responses using GPT-5-mini API.

This script reads prepared prompts from JSONL files and generates assistant
responses using the OpenAI API. Supports checkpoint-based resumption for
crash recovery.

Usage:
    # Process all modes and splits (default)
    python src/llm/data/instruct/3_generate_descriptions.py

    # RAG train only
    python src/llm/data/instruct/3_generate_descriptions.py \
        --rag_mode rag --split train

    # All train data
    python src/llm/data/instruct/3_generate_descriptions.py \
        --rag_mode both --split train

    # Test set only (for validation)
    python src/llm/data/instruct/3_generate_descriptions.py \
        --rag_mode both --split test
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import openai
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

# Load environment variables
load_dotenv()


def load_completed_ids(output_file: Path) -> set[str]:
    """Load already completed sample IDs from output file."""
    completed = set()
    if output_file.exists():
        with open(output_file, encoding="utf-8") as f:
            for line in f:
                try:
                    sample = json.loads(line)
                    sample_id = sample.get("kegg_id") or sample.get("hmdb_id")
                    if sample_id:
                        completed.add(sample_id)
                except json.JSONDecodeError:
                    continue
    return completed


def append_jsonl(filepath: Path, sample: dict) -> None:
    """Append a single sample to JSONL file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(sample, ensure_ascii=False) + "\n")


def generate_descriptions(
    input_dir: Path,
    output_dir: Path,
    rag_mode: str = "both",
    split: str = "both",
    model: str = "gpt-5-mini-2025-08-07",
    temperature: float = 0.7,
    max_retries: int = 3,
    reasoning_effort: str | None = None,
) -> dict:
    """
    Generate description responses for prepared prompts.

    Args:
        input_dir: Directory containing prepared JSONL files
        output_dir: Output directory for generated responses
        rag_mode: "rag", "no_rag", or "both"
        split: "train", "test", or "both"
        model: OpenAI model to use
        temperature: Sampling temperature
        max_retries: Maximum API retry attempts
        reasoning_effort: Reasoning effort level ("low", "medium", "high") or None

    Returns:
        Statistics dict with counts
    """
    # Initialize OpenAI client with retry configuration
    client = OpenAI(max_retries=max_retries)

    # Determine which modes and splits to process
    rag_modes = ["rag", "no_rag"] if rag_mode == "both" else [rag_mode]
    splits = ["train", "test"] if split == "both" else [split]

    # Build list of input files based on mode and split combinations
    input_files = []
    for mode in rag_modes:
        for sp in splits:
            filename = f"{mode}_{sp}.jsonl"
            filepath = input_dir / filename
            if filepath.exists():
                input_files.append(filepath)
            else:
                print(f"Warning: {filepath} not found, skipping")

    if not input_files:
        print(f"No JSONL files found in {input_dir}")
        return {}

    stats = {
        "total_files": len(input_files),
        "total_samples": 0,
        "completed_samples": 0,
        "skipped_samples": 0,
        "failed_samples": 0,
    }

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    for input_file in input_files:
        output_file = output_dir / input_file.name
        print(f"\nProcessing: {input_file.name}")

        # Load completed IDs for checkpoint recovery
        completed_ids = load_completed_ids(output_file)
        if completed_ids:
            print(f"  Resuming from checkpoint: {len(completed_ids)} already completed")

        # Load input samples
        with open(input_file, encoding="utf-8") as f:
            samples = [json.loads(line) for line in f]

        stats["total_samples"] += len(samples)
        file_completed = 0
        file_failed = 0

        for sample in tqdm(samples, desc=f"Generating {input_file.name}"):
            sample_id = sample.get("kegg_id") or sample.get("hmdb_id")

            # Skip if already processed
            if sample_id in completed_ids:
                stats["skipped_samples"] += 1
                continue

            start_time = time.time()

            try:
                # Build API request kwargs
                api_kwargs = {
                    "model": model,
                    "messages": sample["messages"],
                }
                # GPT-5 models don't support custom temperature
                if not model.startswith("gpt-5"):
                    api_kwargs["temperature"] = temperature
                if reasoning_effort:
                    api_kwargs["reasoning_effort"] = reasoning_effort

                response = client.chat.completions.create(**api_kwargs)

                # Add assistant response to messages
                assistant_content = response.choices[0].message.content
                sample["messages"].append({
                    "role": "assistant",
                    "content": assistant_content,
                })
                sample["word_count"] = len(assistant_content.split())
                sample["generation_time_sec"] = round(time.time() - start_time, 3)
                sample["model"] = model
                sample["usage"] = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }

                # Save incrementally for crash recovery
                append_jsonl(output_file, sample)
                file_completed += 1
                stats["completed_samples"] += 1

            except openai.APIConnectionError as e:
                print(f"\n  Connection error for {sample_id}: {e}")
                file_failed += 1
                stats["failed_samples"] += 1
            except openai.RateLimitError as e:
                print(f"\n  Rate limit for {sample_id}: {e}")
                file_failed += 1
                stats["failed_samples"] += 1
            except openai.APIStatusError as e:
                print(f"\n  API error for {sample_id}: {e.status_code} - {e.message}")
                file_failed += 1
                stats["failed_samples"] += 1

        print(f"  Completed: {file_completed}, Failed: {file_failed}")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Generate metabolite description responses using OpenAI API"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default=None,
        help="Input directory with prepared JSONL files. "
             "Defaults to $INSTRUCT_DATA_DIR/description/prompt",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for generated responses. "
             "Defaults to $INSTRUCT_DATA_DIR/description/response",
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
        "--model",
        type=str,
        default="gpt-5-mini-2025-08-07",
        help="OpenAI model to use (default: gpt-5-mini-2025-08-07)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=3,
        help="Maximum API retry attempts (default: 3)",
    )
    parser.add_argument(
        "--reasoning_effort",
        type=str,
        choices=["low", "medium", "high"],
        default=None,
        help="Reasoning effort level for GPT-5 models (default: None, let model decide)",
    )

    args = parser.parse_args()

    # Determine directories
    instruct_dir = os.getenv("INSTRUCT_DATA_DIR")

    if args.input_dir:
        input_dir = Path(args.input_dir)
    elif instruct_dir:
        input_dir = Path(instruct_dir) / "description" / "prompt"
    else:
        print("Error: INSTRUCT_DATA_DIR not set and --input_dir not provided")
        sys.exit(1)

    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif instruct_dir:
        output_dir = Path(instruct_dir) / "description" / "response"
    else:
        print("Error: INSTRUCT_DATA_DIR not set and --output_dir not provided")
        sys.exit(1)

    # Verify API key is set
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not set")
        sys.exit(1)

    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"RAG mode: {args.rag_mode}")
    print(f"Split: {args.split}")
    print(f"Model: {args.model}")
    print(f"Temperature: {args.temperature}")
    print(f"Max retries: {args.max_retries}")
    print(f"Reasoning effort: {args.reasoning_effort or 'auto'}")

    stats = generate_descriptions(
        input_dir=input_dir,
        output_dir=output_dir,
        rag_mode=args.rag_mode,
        split=args.split,
        model=args.model,
        temperature=args.temperature,
        max_retries=args.max_retries,
        reasoning_effort=args.reasoning_effort,
    )

    print("\n=== Statistics ===")
    for key, value in stats.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
