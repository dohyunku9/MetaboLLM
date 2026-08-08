"""
Generate LLM responses on test data for evaluation.

This script loads test data using the same sampling logic as run_instruct.py,
generates responses using either a HuggingFace model or API-based model,
and saves results as JSONL files organized by task.

Usage:
    # HuggingFace base model evaluation
    python src/llm/evaluation/generate_responses.py

    # HuggingFace fine-tuned model evaluation
    python src/llm/evaluation/generate_responses.py \
        --checkpoint_path checkpoints/instruct/instruct__Model__YYYYMMDD-HHMMSS

    # Different HuggingFace base model (e.g., Llama)
    python src/llm/evaluation/generate_responses.py \
        --model_id meta-llama/Llama-3-8B-Instruct

    # OpenAI GPT-5-mini (use api/ prefix)
    python src/llm/evaluation/generate_responses.py \
        --model_id api/gpt-5-mini-2025-08-07

    # OpenAI GPT-5 with reasoning effort
    python src/llm/evaluation/generate_responses.py \
        --model_id api/gpt-5-2025-08-07 \
        --reasoning_effort medium

    # Specific tasks only
    python src/llm/evaluation/generate_responses.py \
        --tasks formula_mcqa formula_short

Requirements:
    pip install transformers peft accelerate pyyaml openai
"""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Set

from dotenv import load_dotenv
from tqdm import tqdm

from llm.evaluation.clients import create_client, parse_model_id
from llm.utils import parse_args

# Load environment variables
load_dotenv()


# =============================================================================
# Configuration
# =============================================================================

DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "configs" / "eval.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Build argparse parser for evaluation."""
    parser = argparse.ArgumentParser(description="Generate LLM responses for evaluation")

    # Config file
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH),
                        help="Path to config YAML file")

    # Model settings
    parser.add_argument("--model_id", type=str, default=None,
                        help="Model ID (e.g., 'Qwen/Qwen3-4B-Instruct' for HF, "
                             "'api/gpt-5-mini-2025-08-07' for OpenAI API)")
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Path to LoRA checkpoint (HuggingFace only, null = base model)")

    # Data settings
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for data sampling")

    # Generation settings
    parser.add_argument("--max_new_tokens", type=int, default=None,
                        help="Maximum new tokens to generate")
    parser.add_argument("--temperature", type=float, default=None,
                        help="Sampling temperature (0 = greedy)")

    # API-specific settings
    parser.add_argument("--max_retries", type=int, default=None,
                        help="Max retry attempts for API calls (API models only)")
    parser.add_argument("--reasoning_effort", type=str, default=None,
                        choices=["low", "medium", "high"],
                        help="Reasoning effort for GPT-5 models (API models only)")

    # Thinking mode (Qwen3 models)
    parser.add_argument("--enable_thinking", action="store_true", default=False,
                        help="Enable thinking mode for Qwen3 models (default: disabled)")
    parser.add_argument("--no-think-prefill", dest="no_think_prefill",
                        action="store_true", default=False,
                        help="Prefill empty <think></think> for thinking models whose "
                             "template ignores enable_thinking (e.g. II-Medical), so they "
                             "answer directly instead of truncating mid-reasoning.")

    # Answer prompting for base models
    parser.add_argument("--force_answer_prompt", action="store_true", default=False,
                        help="Force answer-prompting suffix for mcqa/short tasks "
                             "(auto-enabled for base models unless --no_force_answer_prompt)")
    parser.add_argument("--no_force_answer_prompt", action="store_true", default=False,
                        help="Disable auto answer-prompting even for base models")

    # Output settings
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for results")

    # Resume / incremental saving
    # Resume is the DEFAULT: existing per-task outputs are kept and only
    # missing samples are generated and appended. Use --overwrite to redo.
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="Ignore existing outputs and regenerate from scratch "
                             "(default: resume - skip already-generated samples)")
    parser.add_argument("--save_every", type=int, default=10,
                        help="Flush the output file to disk every N samples (default: 10)")

    # Task filtering
    parser.add_argument("--tasks", type=str, nargs="+", default=None,
                        help="Specific tasks to evaluate (default: all)")

    return parser


def get_effective_config(args: argparse.Namespace, eval_config: dict) -> dict:
    """
    Merge configs with priority: CLI > checkpoint config > eval.yaml.

    Args:
        args: Parsed CLI arguments
        eval_config: Config loaded from eval.yaml

    Returns:
        Merged config dict
    """
    config = eval_config.copy()

    # Get checkpoint path from CLI or config
    checkpoint_path = args.checkpoint_path
    if checkpoint_path is None:
        checkpoint_path = eval_config.get("checkpoint_path")

    config["checkpoint_path"] = checkpoint_path

    # If checkpoint provided, merge checkpoint config for training consistency
    if checkpoint_path:
        checkpoint_config_path = Path(checkpoint_path) / "config.json"
        if checkpoint_config_path.exists():
            with open(checkpoint_config_path, "r") as f:
                checkpoint_config = json.load(f)
            # Merge training config (seed, task_sampling, test_train_ratio)
            for key in ["seed", "task_sampling", "test_train_ratio"]:
                if key in checkpoint_config:
                    config[key] = checkpoint_config[key]

    # CLI overrides (highest priority)
    if args.model_id is not None:
        config["model_id"] = args.model_id
    if args.seed is not None:
        config["seed"] = args.seed
    if args.max_new_tokens is not None:
        config["max_new_tokens"] = args.max_new_tokens
    if args.temperature is not None:
        config["temperature"] = args.temperature
    if args.max_retries is not None:
        config["max_retries"] = args.max_retries
    if args.reasoning_effort is not None:
        config["reasoning_effort"] = args.reasoning_effort
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    if args.tasks is not None:
        config["tasks"] = args.tasks
    config["overwrite"] = args.overwrite
    config["save_every"] = args.save_every
    if args.enable_thinking:
        config["enable_thinking"] = True
    if args.no_think_prefill:
        config["no_think_prefill"] = True
    if args.force_answer_prompt:
        config["force_answer_prompt"] = True
    if args.no_force_answer_prompt:
        config["force_answer_prompt"] = False

    return config


# =============================================================================
# Data Loading (same logic as run_instruct.py)
# =============================================================================

def load_eval_data(
    data_dir: Path,
    task_sampling: Optional[Dict[str, int]] = None,
    test_train_ratio: float = 0.1,
    seed: int = 42,
    tasks: Optional[List[str]] = None,
) -> Dict[str, List[dict]]:
    """
    Load test data grouped by task_name.

    Uses IDENTICAL sampling logic as run_instruct.py to ensure
    the same test samples are used for evaluation.

    Args:
        data_dir: Root directory containing category subdirectories with JSONL files
        task_sampling: Dict of task_name -> train_count for non-presplit files
        test_train_ratio: Ratio of test to train (default 0.1 = 10:1)
        seed: Random seed for reproducibility (must match training)
        tasks: Optional list of specific tasks to load (None = all)

    Returns:
        Dict mapping task_name to list of test samples
    """
    random.seed(seed)

    task_sampling = task_sampling or {}

    # Find all JSONL files recursively
    jsonl_files = sorted(data_dir.rglob("*.jsonl"))

    if not jsonl_files:
        raise FileNotFoundError(f"No JSONL files found in {data_dir}")

    print(f"  Found {len(jsonl_files)} JSONL files")

    # Separate storage for presplit vs regular files
    presplit_train: Dict[str, list] = {}
    presplit_test: Dict[str, list] = {}
    regular_samples: Dict[str, list] = {}

    for jsonl_file in jsonl_files:
        # Skip reasoning_raw (not for training)
        if "reasoning_raw" in jsonl_file.name:
            continue

        # Skip prompt-only files (no assistant responses)
        if "/prompt/" in str(jsonl_file):
            continue

        # Detect pre-split files (by filename suffix OR parent directory name)
        is_train_suffix = jsonl_file.stem.endswith("_train")
        is_test_suffix = jsonl_file.stem.endswith("_test")
        is_train_dir = jsonl_file.parent.name == "train"
        is_test_dir = jsonl_file.parent.name == "test"
        is_train_file = is_train_suffix or is_train_dir
        is_test_file = is_test_suffix or is_test_dir
        is_presplit = is_train_file or is_test_file

        # Extract task name
        if is_train_suffix or is_test_suffix:
            # Filename suffix: "rag_train" -> "rag", prefix with grandparent dir
            base_name = jsonl_file.stem.rsplit("_", 1)[0]  # "rag" or "no_rag"
            grandparent = jsonl_file.parent.parent.name  # "description"
            task_name = f"{grandparent}_{base_name}"  # "description_rag"
        elif is_train_dir or is_test_dir:
            # Directory-based: "test/formula_to_name_mcqa.jsonl" -> "formula_to_name_mcqa"
            task_name = jsonl_file.stem
        else:
            task_name = jsonl_file.stem

        # Skip if not in requested tasks
        if tasks is not None and task_name not in tasks:
            continue

        # Load samples
        samples = []
        with open(jsonl_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))

        if not samples:
            continue

        # Route samples to appropriate storage
        if is_presplit:
            if is_train_file:
                if task_name not in presplit_train:
                    presplit_train[task_name] = []
                presplit_train[task_name].extend(samples)
            else:
                if task_name not in presplit_test:
                    presplit_test[task_name] = []
                presplit_test[task_name].extend(samples)
        else:
            if task_name not in regular_samples:
                regular_samples[task_name] = []
            regular_samples[task_name].extend(samples)

    # Collect test samples by task
    test_by_task: Dict[str, List[dict]] = {}

    # Add presplit test data (use all test samples)
    print(f"\n  Pre-split files (test):")
    for task_name in sorted(presplit_test.keys()):
        test_samples = presplit_test[task_name]
        test_by_task[task_name] = test_samples
        print(f"    {task_name}: {len(test_samples):,} samples")

    # Process regular files with same sampling logic as training
    print(f"\n  Sampled files (test = train × {test_train_ratio}):")
    for task_name in sorted(regular_samples.keys()):
        samples = regular_samples[task_name]
        random.shuffle(samples)  # Same shuffle with same seed

        # Get train count from task_sampling, default to all
        train_count = task_sampling.get(task_name, len(samples))
        test_count = int(train_count * test_train_ratio)

        # Ensure we have enough samples
        if train_count + test_count > len(samples):
            train_count = min(train_count, len(samples))
            test_count = min(test_count, len(samples) - train_count)

        # Test samples start after train samples (same as training)
        test_samples = samples[train_count:train_count + test_count]

        test_by_task[task_name] = test_samples
        print(f"    {task_name}: {len(test_samples):,} samples")

    total_test = sum(len(samples) for samples in test_by_task.values())
    print(f"\n  Total test samples: {total_test:,}")

    return test_by_task


# =============================================================================
# Resume helpers (incremental saving)
# =============================================================================

def sample_key(record: dict) -> str:
    """
    Stable identifier for a sample, based on its prompt (non-assistant messages).

    The same function is applied to input samples and to previously saved output
    records, so resume is order-independent and avoids duplicates even if the
    sampling order changes. The assistant message (ground truth) is excluded so
    the key reflects only the model input.
    """
    prompt_messages = [m for m in record.get("messages", []) if m.get("role") != "assistant"]
    payload = json.dumps(prompt_messages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def load_done_keys(output_file: Path) -> Set[str]:
    """
    Load keys of already-generated samples from an existing output JSONL.

    Each line is parsed independently; a truncated/corrupt trailing line (e.g.
    from an interrupted write) is silently skipped, so that sample will be
    regenerated rather than lost.
    """
    done: Set[str] = set()
    if not output_file.exists():
        return done
    with open(output_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # Truncated last line from an interrupted run; ignore it.
                continue
            done.add(sample_key(record))
    return done


# =============================================================================
# Main
# =============================================================================

def main():
    # Parse arguments (YAML defaults + CLI overrides)
    args, eval_config = parse_args(DEFAULT_CONFIG_PATH, build_parser)

    # Merge with checkpoint config if provided
    config = get_effective_config(args, eval_config)

    checkpoint_path = config.get("checkpoint_path")
    model_id = config["model_id"]

    # Parse model ID to determine backend
    backend, model_name = parse_model_id(model_id)

    # Validate: model_id override and checkpoint_path are mutually exclusive for API
    if backend == "api" and checkpoint_path is not None:
        raise ValueError(
            "Cannot specify checkpoint_path with API models (api/ prefix). "
            "API models don't support LoRA adapters."
        )

    # Determine model type and output directory name
    if backend == "api":
        model_type = "api"
        output_name = f"api__{model_name}"
    elif checkpoint_path:
        checkpoint_name = Path(checkpoint_path).name
        output_name = checkpoint_name
        model_type = "instruct"
    else:
        safe_model_name = model_name.replace("/", "_")
        output_name = f"base__{safe_model_name}"
        model_type = "base"

    output_dir = Path(config["output_dir"]) / output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Print configuration
    print("=" * 60)
    print("Evaluation: Generate LLM Responses")
    print("=" * 60)
    print(f"Model ID: {model_id}")
    print(f"Backend: {backend}")
    print(f"Model name: {model_name}")
    print(f"Checkpoint: {checkpoint_path or 'None (base model)'}")
    print(f"Model type: {model_type}")
    print(f"Seed: {config.get('seed', 42)}")
    print(f"Max new tokens: {config.get('max_new_tokens', 512)}")
    print(f"Temperature: {config.get('temperature', 0)}")
    if backend == "api":
        print(f"Max retries: {config.get('max_retries', 3)}")
        print(f"Reasoning effort: {config.get('reasoning_effort') or 'auto'}")
    if backend == "huggingface":
        print(f"Enable thinking: {config.get('enable_thinking', False)}")
        print(f"No-think prefill: {config.get('no_think_prefill', False)}")
    print(f"Force answer prompt: {config.get('force_answer_prompt', 'auto (base=True)')}")
    print(f"Output dir: {output_dir}")
    if config.get("tasks"):
        print(f"Tasks: {config['tasks']}")
    print("=" * 60)

    resume = not config.get("overwrite", False)
    save_every = max(1, config.get("save_every", 10))

    # Load test data FIRST (cheap) so we can decide whether any work remains
    # before paying the cost of loading the model.
    print(f"\n[1/3] Loading test data...")
    instruct_data_dir = Path(os.getenv(
        "INSTRUCT_DATA_DIR",
        "data/llm/instruct"
    ))

    test_by_task = load_eval_data(
        data_dir=instruct_data_dir,
        task_sampling=config.get("task_sampling", {}),
        test_train_ratio=config.get("test_train_ratio", 0.1),
        seed=config.get("seed", 42),
        tasks=config.get("tasks"),
    )

    # Resume bookkeeping: per-task set of already-generated sample keys.
    print(f"\n[2/3] Checking existing outputs (resume={'on' if resume else 'OFF (overwrite)'})...")
    done_keys_by_task: Dict[str, Set[str]] = {}
    remaining_total = 0
    for task_name, samples in test_by_task.items():
        output_file = output_dir / f"{task_name}.jsonl"
        done = load_done_keys(output_file) if resume else set()
        done_keys_by_task[task_name] = done
        remaining = sum(1 for s in samples if sample_key(s) not in done)
        remaining_total += remaining
        print(f"    {task_name}: {len(done):,} done, {remaining:,} remaining")

    if remaining_total == 0:
        print("\n" + "=" * 60)
        print("All samples already generated - nothing to do. Skipping model load.")
        print(f"Output directory: {output_dir}")
        print("=" * 60)
        return

    # Create model client (only now that we know there is work to do)
    print(f"\n[3/3] Creating model client and generating responses...")
    client = create_client(
        model_id=model_id,
        checkpoint_path=checkpoint_path,
        attn_implementation=config.get("attn_implementation"),
        max_retries=config.get("max_retries", 3),
        reasoning_effort=config.get("reasoning_effort"),
        enable_thinking=config.get("enable_thinking", False),
        no_think_prefill=config.get("no_think_prefill", False),
    )

    max_new_tokens = config.get("max_new_tokens", 512)
    temperature = config.get("temperature", 0)

    # Answer prompting: auto-enable for base models unless explicitly disabled
    use_answer_prompt = config.get("force_answer_prompt")
    if use_answer_prompt is None:
        use_answer_prompt = (model_type != "api")

    ANSWER_PREFIX = {
        "mcqa": "The answer is: (",
        "short_answer": "The answer is:",
    }
    FORMAT_MAX_TOKENS = {
        "mcqa": 100,
        "short_answer": 100,
    }

    if use_answer_prompt:
        print(f"Answer prompting: ENABLED (model_type={model_type})")
        print(f"  Per-format max_new_tokens: {FORMAT_MAX_TOKENS}")
    else:
        print(f"Answer prompting: disabled")

    total_generated = 0
    total_skipped = 0
    total_tasks = len(test_by_task)

    try:
        for task_idx, (task_name, samples) in enumerate(test_by_task.items(), 1):
            output_file = output_dir / f"{task_name}.jsonl"
            done = done_keys_by_task.get(task_name, set())
            to_do = [s for s in samples if sample_key(s) not in done]
            skipped = len(samples) - len(to_do)
            total_skipped += skipped
            print(f"\n[{task_idx}/{total_tasks}] {task_name}: "
                  f"{len(to_do)} to generate, {skipped} already done")
            if not to_do:
                continue

            # Append when resuming an existing file, otherwise start fresh.
            mode = "a" if (resume and output_file.exists()) else "w"
            out_f = open(output_file, mode, encoding="utf-8")
            since_flush = 0
            for sample in tqdm(to_do, desc=task_name):
                messages = sample["messages"]
                task_format = sample.get("format", "")
                effective_max_tokens = max_new_tokens
                assistant_prefix = None

                if use_answer_prompt and task_format in ANSWER_PREFIX:
                    assistant_prefix = ANSWER_PREFIX[task_format]
                    effective_max_tokens = FORMAT_MAX_TOKENS[task_format]

                # Fix C/D: for mcqa, inject a suffix into the last user message
                # to reinforce single-letter output and, for Qwen3, suppress thinking.
                gen_messages = messages
                if task_format == "mcqa":
                    suffix = ""
                    if use_answer_prompt:
                        suffix += "\n\nAnswer (single letter only):"
                    if "qwen3" in model_id.lower() and not config.get("enable_thinking", False):
                        suffix += " /no_think"
                    if suffix:
                        last_user_idx = max(
                            (i for i, m in enumerate(messages) if m["role"] == "user"),
                            default=None,
                        )
                        if last_user_idx is not None:
                            gen_messages = list(messages)
                            gen_messages[last_user_idx] = {
                                **gen_messages[last_user_idx],
                                "content": gen_messages[last_user_idx]["content"] + suffix,
                            }

                # Generate response
                result = client.generate(
                    messages=gen_messages,
                    max_new_tokens=effective_max_tokens,
                    temperature=temperature,
                    assistant_prefix=assistant_prefix,
                )

                # Extract ground truth (last assistant message)
                ground_truth = None
                for msg in reversed(sample["messages"]):
                    if msg["role"] == "assistant":
                        ground_truth = msg["content"]
                        break

                # Build result with all original fields + evaluation fields
                output = {
                    **sample,
                    "ground_truth": ground_truth,
                    "llm_response": result.response,
                    "model_type": model_type,
                    "backend": backend,
                    "checkpoint_path": checkpoint_path,
                }

                # Add optional fields if available
                if result.usage is not None:
                    output["usage"] = result.usage
                if result.generation_time_sec is not None:
                    output["generation_time_sec"] = result.generation_time_sec

                # Write incrementally so an interrupted job keeps its progress.
                out_f.write(json.dumps(output, ensure_ascii=False) + "\n")
                total_generated += 1
                since_flush += 1
                if since_flush >= save_every:
                    out_f.flush()
                    since_flush = 0

            out_f.flush()
            os.fsync(out_f.fileno())
            out_f.close()
            print(f"  Saved to: {output_file}")

    finally:
        # Clean up client resources
        client.close()

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Tasks processed: {total_tasks}")
    print(f"Samples generated this run: {total_generated}")
    print(f"Samples skipped (already done): {total_skipped}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
