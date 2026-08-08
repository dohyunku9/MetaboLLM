"""
Analyze token lengths of Instruct dataset.

Analyzes instruction tuning data and provides detailed statistics:
- Total token count (chat template applied)
- Role-wise breakdown (system/user/assistant)
- Per-task and per-file statistics

Saves results to data directory as summary_tokens.txt.

Usage:
    python src/llm/data/instruct/analyze_token_lengths.py
    python src/llm/data/instruct/analyze_token_lengths.py --config src/llm/configs/instruct.yaml
"""

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from dotenv import load_dotenv

# Load environment variables (takes priority over config)
load_dotenv()


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def format_statistics(lengths: np.ndarray, name: str) -> list:
    """Format token length statistics for a dataset."""
    if len(lengths) == 0:
        return [f"\n{name}: No data"]

    lines = []
    lines.append(f"\n{'=' * 70}")
    lines.append(f"{name} (n={len(lengths):,})")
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
    bins = [0, 256, 512, 1024, 1536, 2048, 4096, 8192, float('inf')]
    labels = ["0-256", "256-512", "512-1024", "1024-1536", "1536-2048", "2048-4096", "4096-8192", "8192+"]
    for i in range(len(bins) - 1):
        count = np.sum((lengths >= bins[i]) & (lengths < bins[i + 1]))
        pct = 100 * count / len(lengths)
        lines.append(f"{labels[i]:12s}: {count:6,d} ({pct:5.1f}%)")

    return lines


def analyze_instruct_dataset(tokenizer, data_dir: Path) -> dict:
    """
    Analyze Instruct dataset token lengths.

    Returns dict with:
        - total_lengths: chat template applied total token counts
        - system_lengths, user_lengths, assistant_lengths: role-wise counts
        - lengths_by_task: {task_name: [lengths]}
        - lengths_by_file: {rel_path: np.array}
        - info: metadata
    """
    info = {"jsonl_count": 0, "total_samples": 0, "skipped_files": []}

    # Find all JSONL files (skip prompt-only and reasoning_raw)
    jsonl_files = sorted(data_dir.rglob("*.jsonl"))
    jsonl_files = [
        f for f in jsonl_files
        if "reasoning_raw" not in f.name and "/prompt/" not in str(f)
    ]

    if not jsonl_files:
        return {
            "total_lengths": np.array([]),
            "system_lengths": np.array([]),
            "user_lengths": np.array([]),
            "assistant_lengths": np.array([]),
            "lengths_by_task": {},
            "lengths_by_file": {},
            "info": info,
        }

    info["jsonl_count"] = len(jsonl_files)

    # Statistics containers
    total_lengths = []
    system_lengths = []
    user_lengths = []
    assistant_lengths = []
    lengths_by_task = defaultdict(list)
    lengths_by_file = {}

    for jsonl_file in jsonl_files:
        file_lengths = []
        rel_path = str(jsonl_file.relative_to(data_dir))

        with open(jsonl_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                sample = json.loads(line)
                messages = sample.get("messages", [])

                if not messages:
                    continue

                # Task name from sample or file
                task_name = sample.get("task_name", jsonl_file.stem)

                # === Total token count (chat template applied) ===
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                tokens = tokenizer(text, truncation=False, add_special_tokens=False)["input_ids"]
                total_len = len(tokens)
                total_lengths.append(total_len)
                lengths_by_task[task_name].append(total_len)
                file_lengths.append(total_len)

                # === Role-wise token counts ===
                sys_len = 0
                usr_len = 0
                asst_len = 0

                for msg in messages:
                    role = msg.get("role", "")
                    content = msg.get("content", "")
                    if not content:
                        continue

                    msg_tokens = tokenizer(content, truncation=False, add_special_tokens=False)["input_ids"]
                    msg_len = len(msg_tokens)

                    if role == "system":
                        sys_len += msg_len
                    elif role == "user":
                        usr_len += msg_len
                    elif role == "assistant":
                        asst_len += msg_len

                system_lengths.append(sys_len)
                user_lengths.append(usr_len)
                assistant_lengths.append(asst_len)

                info["total_samples"] += 1

        if file_lengths:
            lengths_by_file[rel_path] = np.array(file_lengths)

    return {
        "total_lengths": np.array(total_lengths),
        "system_lengths": np.array(system_lengths),
        "user_lengths": np.array(user_lengths),
        "assistant_lengths": np.array(assistant_lengths),
        "lengths_by_task": lengths_by_task,
        "lengths_by_file": lengths_by_file,
        "info": info,
    }


def format_task_statistics(lengths_by_task: dict) -> list:
    """Format statistics by task."""
    lines = []
    lines.append(f"\n{'=' * 70}")
    lines.append("STATISTICS BY TASK")
    lines.append("=" * 70)

    for task_name in sorted(lengths_by_task.keys()):
        lengths = np.array(lengths_by_task[task_name])
        if len(lengths) == 0:
            continue
        p95 = np.percentile(lengths, 95)
        lines.append(f"\n{task_name}:")
        lines.append(f"  Count: {len(lengths):,}, Min: {lengths.min()}, Max: {lengths.max()}")
        lines.append(f"  Mean: {lengths.mean():.1f}, Median: {np.median(lengths):.1f}, P95: {p95:.0f}")

    return lines


def format_file_statistics(lengths_by_file: dict) -> list:
    """Format statistics by file."""
    lines = []
    lines.append(f"\n{'=' * 70}")
    lines.append("STATISTICS BY FILE")
    lines.append("=" * 70)

    for file_path in sorted(lengths_by_file.keys()):
        lengths = lengths_by_file[file_path]
        if len(lengths) == 0:
            continue
        p95 = np.percentile(lengths, 95)
        lines.append(f"\n{file_path}:")
        lines.append(f"  Count: {len(lengths):,}, Min: {lengths.min()}, Max: {lengths.max()}")
        lines.append(f"  Mean: {lengths.mean():.1f}, Median: {np.median(lengths):.1f}, P95: {p95:.0f}")

    return lines


def main():
    parser = argparse.ArgumentParser(description="Analyze token lengths of instruction data")
    parser.add_argument(
        "--config",
        type=str,
        default="src/llm/configs/instruct.yaml",
        help="Path to config YAML file",
    )
    args = parser.parse_args()

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config not found: {config_path}")
        return

    config = load_config(config_path)

    # Environment variables (takes priority)
    default_cache = Path(__file__).resolve().parents[4] / ".cache" / "huggingface"
    hf_cache = os.getenv("HF_CACHE", str(default_cache))
    hf_datasets_cache = os.getenv("HF_DATASETS_CACHE", str(Path(hf_cache) / "datasets"))
    instruct_data_dir = os.getenv("INSTRUCT_DATA_DIR", "data/llm/instruct")
    model_id = config["model_id"]

    # Set environment before loading tokenizer
    os.environ["HF_HOME"] = hf_cache
    os.environ["HUGGINGFACE_HUB_CACHE"] = hf_cache
    os.environ["TRANSFORMERS_CACHE"] = hf_cache
    os.environ["HF_DATASETS_CACHE"] = hf_datasets_cache

    print("=" * 70)
    print("Token Length Analysis")
    print("=" * 70)
    print(f"Model: {model_id}")
    print(f"HF cache: {hf_cache}")
    print(f"Data dir: {instruct_data_dir}")

    # Load tokenizer
    from transformers import AutoTokenizer
    print(f"\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    print(f"Vocab size: {tokenizer.vocab_size}")

    # Analyze dataset
    data_dir = Path(instruct_data_dir)
    print(f"\nAnalyzing dataset...")
    result = analyze_instruct_dataset(tokenizer, data_dir)

    total_lengths = result["total_lengths"]
    system_lengths = result["system_lengths"]
    user_lengths = result["user_lengths"]
    assistant_lengths = result["assistant_lengths"]
    lengths_by_task = result["lengths_by_task"]
    lengths_by_file = result["lengths_by_file"]
    info = result["info"]

    if len(total_lengths) == 0:
        print("No samples found!")
        return

    # Build output
    lines = []
    lines.append("=" * 70)
    lines.append("TOKEN LENGTH ANALYSIS")
    lines.append("=" * 70)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Model: {model_id}")
    lines.append(f"HF cache: {hf_cache}")
    lines.append(f"Data dir: {instruct_data_dir}")
    lines.append(f"JSONL files analyzed: {info['jsonl_count']}")
    lines.append(f"Total samples: {info['total_samples']:,}")
    lines.append(f"Vocab size: {tokenizer.vocab_size}")

    # === Total token statistics (chat template applied) ===
    lines.extend(format_statistics(total_lengths, "TOTAL (Chat Template Applied)"))

    # === Role-wise statistics ===
    lines.append(f"\n{'=' * 70}")
    lines.append("ROLE-WISE TOKEN STATISTICS")
    lines.append("=" * 70)

    for role_name, role_lengths in [
        ("System", system_lengths),
        ("User (Prompt)", user_lengths),
        ("Assistant (Response)", assistant_lengths),
    ]:
        if len(role_lengths) > 0 and role_lengths.sum() > 0:
            lines.append(f"\n--- {role_name} ---")
            lines.append(f"Mean: {role_lengths.mean():.1f}, Median: {np.median(role_lengths):.1f}")
            lines.append(f"Min: {role_lengths.min()}, Max: {role_lengths.max()}")
            lines.append(f"P95: {np.percentile(role_lengths, 95):.0f}, P99: {np.percentile(role_lengths, 99):.0f}")

    # Prompt (system + user) vs Response (assistant)
    prompt_lengths = system_lengths + user_lengths
    lines.append(f"\n--- Prompt (System + User) vs Response (Assistant) ---")
    lines.append(f"Prompt:   Mean {prompt_lengths.mean():.0f}, P95 {np.percentile(prompt_lengths, 95):.0f}, P99 {np.percentile(prompt_lengths, 99):.0f}")
    lines.append(f"Response: Mean {assistant_lengths.mean():.0f}, P95 {np.percentile(assistant_lengths, 95):.0f}, P99 {np.percentile(assistant_lengths, 99):.0f}")

    # Task-level statistics
    lines.extend(format_task_statistics(lengths_by_task))

    # File-level statistics
    lines.extend(format_file_statistics(lengths_by_file))

    # Summary and recommendations
    lines.append(f"\n{'=' * 70}")
    lines.append("SUMMARY & RECOMMENDATIONS")
    lines.append("=" * 70)

    max_seq_length = config.get("max_seq_length", 1536)
    lines.append(f"\nMax sequence length (from config): {max_seq_length}")

    # Truncation analysis
    truncated = np.sum(total_lengths > max_seq_length)
    lines.append(f"\n--- Truncation Analysis ---")
    lines.append(f"Samples exceeding max_seq_length ({max_seq_length}):")
    lines.append(f"  {truncated:,} / {len(total_lengths):,} ({100*truncated/len(total_lengths):.2f}%)")

    # Check how many samples would have prompt truncated (marker cut off)
    prompt_exceeds = np.sum(prompt_lengths > max_seq_length)
    lines.append(f"\nSamples where Prompt > max_seq_length (assistant marker truncated):")
    lines.append(f"  {prompt_exceeds:,} / {len(prompt_lengths):,} ({100*prompt_exceeds/len(prompt_lengths):.2f}%)")

    # Recommendation
    p95 = np.percentile(total_lengths, 95)
    p99 = np.percentile(total_lengths, 99)
    lines.append(f"\n--- Recommendation ---")
    lines.append(f"Total P95: {p95:.0f}")
    lines.append(f"Total P99: {p99:.0f}")

    if max_seq_length < p95:
        lines.append(f"\nWARNING: Current max_seq_length ({max_seq_length}) is below P95 ({p95:.0f})")
        lines.append(f"Consider increasing to at least {int(p95)}")
    elif max_seq_length < p99:
        lines.append(f"\nINFO: Current max_seq_length ({max_seq_length}) covers P95 but not P99 ({p99:.0f})")
    else:
        lines.append(f"\nOK: Current max_seq_length ({max_seq_length}) covers P99 ({p99:.0f})")

    # Print to console
    output_text = "\n".join(lines)
    print(output_text)

    # Save to file
    output_path = data_dir / "summary_tokens.txt"
    with open(output_path, "w") as f:
        f.write(output_text)
    print(f"\n\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
