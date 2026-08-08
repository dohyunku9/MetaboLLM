"""
Instruction tuning of Qwen3-4B-Instruct with LoRA for metabolite domain.

This script trains on instruction data only (chat format).
- Instruct data: Masked NTP (only assistant response gets loss)
- Loads multiple JSONL files from instruct data directory
- Supports per-file sampling for balanced training

Usage:
    python src/llm/run_instruct.py
    python src/llm/run_instruct.py --config src/llm/configs/instruct.yaml

Requirements:
    pip install transformers datasets peft accelerate pyyaml
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from datasets import load_dataset, concatenate_datasets
from dotenv import load_dotenv
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

from llm.utils import (
    str2bool,
    setup_environment,
    parse_args,
    cleanup_checkpoints,
    print_config,
    generate_run_name,
    get_output_dir,
    setup_pad_token,
)

# Load environment variables (takes priority over config)
load_dotenv()


# =============================================================================
# Configuration Loading
# =============================================================================

DEFAULT_CONFIG_PATH = Path(__file__).parent / "configs" / "instruct.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Build argparse parser with explicit type definitions."""
    parser = argparse.ArgumentParser(description="Instruction tuning with LoRA")

    # Config file
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH),
                        help="Path to config YAML file")
    parser.add_argument("--init_from", type=str, default=None,
                        help="Path to CPT checkpoint to initialize LoRA from")
    parser.add_argument("--run_suffix", type=str, default=None,
                        help="Suffix appended to run name (for array jobs)")

    # Model
    parser.add_argument("--model_id", type=str)

    # Training hyperparameters
    parser.add_argument("--learning_rate", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--grad_accum", type=int)
    parser.add_argument("--max_seq_length", type=int)
    parser.add_argument("--warmup_ratio", type=float)
    parser.add_argument("--save_steps", type=int)
    parser.add_argument("--logging_steps", type=int)

    # Gradient checkpointing
    parser.add_argument("--gradient_checkpointing", type=str2bool)

    # QLoRA (4-bit quantization)
    parser.add_argument("--use_qlora", type=str2bool,
                        help="Enable 4-bit QLoRA quantization for memory efficiency")

    # torch.compile (GPU optimization)
    parser.add_argument("--torch_compile", type=str2bool,
                        help="Enable torch.compile for GPU kernel optimization")

    # LoRA configuration
    parser.add_argument("--lora_r", type=int,
                        help="LoRA rank (default from config)")
    parser.add_argument("--lora_alpha", type=int,
                        help="LoRA alpha (default from config, typically 2*r)")
    parser.add_argument("--lora_dropout", type=float)

    # Sampling
    parser.add_argument("--max_samples_per_file", type=int,
                        help="Max samples to use per JSONL file (for balancing)")
    parser.add_argument("--seed", type=int,
                        help="Random seed for data sampling (default: 42)")

    return parser


# =============================================================================
# Helper Functions
# =============================================================================

def get_assistant_marker_ids(tokenizer) -> List[int]:
    """
    Auto-detect assistant response marker tokens from the tokenizer's chat template.

    Uses add_generation_prompt to extract the exact token sequence that precedes
    assistant responses. Works for any model with a chat template (Qwen, Gemma, Llama, etc.).
    """
    dummy = [{"role": "user", "content": "test"}]
    with_prompt = tokenizer.apply_chat_template(
        dummy, tokenize=True, add_generation_prompt=True,
    )
    without_prompt = tokenizer.apply_chat_template(
        dummy, tokenize=True, add_generation_prompt=False,
    )
    return with_prompt[len(without_prompt):]


def find_assistant_start(input_ids: List[int], marker_ids: List[int]) -> int:
    """
    Find the start position of assistant response in tokenized input.

    Returns the position after the marker, or -1 if not found.
    """
    marker_len = len(marker_ids)
    for i in range(len(input_ids) - marker_len + 1):
        if input_ids[i:i + marker_len] == marker_ids:
            return i + marker_len

    return -1


def load_instruct_data(
    data_dir: Path,
    task_sampling: Optional[Dict[str, int]] = None,
    test_train_ratio: float = 0.1,
    seed: int = 42,
) -> tuple:
    """
    Load instruction data with task-specific sampling.

    Handles two types of files:
    - Pre-split files (*_train.jsonl, *_test.jsonl): Use as-is
    - Regular files: Sample train_count from task_sampling, test = train * ratio

    Args:
        data_dir: Root directory containing category subdirectories with JSONL files
        task_sampling: Dict of task_name -> train_count for non-presplit files
        test_train_ratio: Ratio of test to train (default 0.1 = 10:1)
        seed: Random seed for reproducibility

    Returns:
        Tuple of (train_samples, eval_samples)
    """
    import random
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
            print(f"    [SKIP] {jsonl_file.name} (prompt-only)")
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
            # Directory-based: "train/formula_to_name_mcqa.jsonl" -> "formula_to_name_mcqa"
            task_name = jsonl_file.stem
        else:
            task_name = jsonl_file.stem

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

    # Collect all train and test samples
    all_train = []
    all_test = []
    stats = []

    # Add presplit data first (use all)
    print(f"\n  Pre-split files:")
    for task_name in sorted(presplit_train.keys()):
        train_samples = presplit_train[task_name]
        test_samples = presplit_test.get(task_name, [])
        all_train.extend(train_samples)
        all_test.extend(test_samples)
        stats.append((task_name, len(train_samples), len(test_samples), "presplit"))
        print(f"    {task_name}: train {len(train_samples):,}, test {len(test_samples):,}")

    # Process regular files with sampling
    print(f"\n  Sampled files (test = train × {test_train_ratio}):")
    for task_name in sorted(regular_samples.keys()):
        samples = regular_samples[task_name]
        random.shuffle(samples)

        # Get train count from task_sampling, default to all
        train_count = task_sampling.get(task_name, len(samples))
        test_count = int(train_count * test_train_ratio)

        # Ensure we have enough samples
        if train_count + test_count > len(samples):
            print(f"    WARNING: {task_name} has only {len(samples):,} samples, "
                  f"requested {train_count + test_count:,}")
            train_count = min(train_count, len(samples))
            test_count = min(test_count, len(samples) - train_count)

        # Sample train and test (non-overlapping)
        train_samples = samples[:train_count]
        test_samples = samples[train_count:train_count + test_count]

        all_train.extend(train_samples)
        all_test.extend(test_samples)
        stats.append((task_name, len(train_samples), len(test_samples), "sampled"))
        print(f"    {task_name}: train {len(train_samples):,}, test {len(test_samples):,} "
              f"(from {len(samples):,})")

    # Shuffle train and test
    random.shuffle(all_train)
    random.shuffle(all_test)

    print(f"\n  Final counts:")
    print(f"    Train: {len(all_train):,}")
    print(f"    Test/Eval: {len(all_test):,}")

    return all_train, all_test


# =============================================================================
# Main Training Function
# =============================================================================

def main():
    # Parse arguments (YAML defaults + CLI overrides)
    args, config = parse_args(DEFAULT_CONFIG_PATH, build_parser)

    # Setup environment
    setup_environment(config)

    # Generate run name
    run_name = generate_run_name("instruct", config["model_id"])
    if args.run_suffix:
        run_name = f"{run_name}-{args.run_suffix}"

    # Output directory
    output_dir = get_output_dir("instruct", run_name)

    print("=" * 60)
    print(f"Instruction Tuning for Metabolite Domain ({config['model_id']})")
    print("=" * 60)

    print_config(config, run_name)

    # -------------------------------------------------------------------------
    # 1. Load Tokenizer
    # -------------------------------------------------------------------------
    model_id = config["model_id"]
    print(f"\n[1/5] Loading tokenizer: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
    )

    setup_pad_token(tokenizer)

    print(f"  - Vocab size: {tokenizer.vocab_size}")
    print(f"  - EOS token: {tokenizer.eos_token}")
    print(f"  - Pad token: {tokenizer.pad_token}")

    # -------------------------------------------------------------------------
    # 2. Load Instruct Dataset
    # -------------------------------------------------------------------------
    # .env takes priority (config path values removed)
    instruct_data_dir = Path(os.getenv("INSTRUCT_DATA_DIR", "data/llm/instruct"))
    print(f"\n[2/5] Loading Instruct dataset from: {instruct_data_dir}")

    if not instruct_data_dir.exists():
        raise FileNotFoundError(
            f"Instruct data directory not found at {instruct_data_dir}. "
            "Run 'python src/llm/data/instruct/create_instruct_data.py' first."
        )

    # Load with task-specific sampling
    task_sampling = config.get("task_sampling", {})
    test_train_ratio = config.get("test_train_ratio", 0.1)

    train_samples, eval_samples = load_instruct_data(
        instruct_data_dir,
        task_sampling=task_sampling,
        test_train_ratio=test_train_ratio,
        seed=config.get("seed", 42),
    )

    # Convert to HuggingFace datasets
    from datasets import Dataset
    train_dataset = Dataset.from_list(train_samples)
    eval_dataset = Dataset.from_list(eval_samples)

    # -------------------------------------------------------------------------
    # 3. Preprocess and Tokenize Dataset
    # -------------------------------------------------------------------------
    print(f"\n[3/5] Preprocessing and tokenizing dataset...")

    max_seq_length = config["max_seq_length"]

    # Auto-detect assistant marker from chat template
    marker_ids = get_assistant_marker_ids(tokenizer)
    print(f"  - Assistant marker: {tokenizer.decode(marker_ids)!r} ({len(marker_ids)} tokens)")

    # Counter for logging
    assistant_not_found_count = [0]
    truncated_count = [0]

    def preprocess_instruct(examples):
        """Preprocess Instruct data: apply chat template and mask non-assistant tokens."""
        all_input_ids = []
        all_labels = []

        for messages in examples["messages"]:
            # Apply chat template
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )

            # Tokenize
            tokenized = tokenizer(
                text,
                truncation=True,
                max_length=max_seq_length,
                padding=False,
            )

            input_ids = tokenized["input_ids"]

            # Track truncation
            if len(tokenizer.encode(text, add_special_tokens=False)) > max_seq_length:
                truncated_count[0] += 1

            # Find assistant response start position
            assistant_start = find_assistant_start(input_ids, marker_ids)

            if assistant_start == -1:
                assistant_not_found_count[0] += 1
                if assistant_not_found_count[0] <= 5:
                    print(f"  WARNING: Assistant marker not found. Using full NTP. "
                          f"(count: {assistant_not_found_count[0]})")
                assistant_start = 0

            # Create labels: -100 for non-assistant tokens
            labels = [-100] * assistant_start + input_ids[assistant_start:]

            all_input_ids.append(input_ids)
            all_labels.append(labels)

        return {
            "input_ids": all_input_ids,
            "labels": all_labels,
        }

    # Process train dataset
    preprocessing_num_proc = config.get("preprocessing_num_proc", 1)
    print(f"  - Tokenizing train set (num_proc={preprocessing_num_proc})...")
    processed_train = train_dataset.map(
        preprocess_instruct,
        batched=True,
        num_proc=preprocessing_num_proc if preprocessing_num_proc > 1 else None,
        remove_columns=train_dataset.column_names,
        desc="Tokenizing train",
    )

    # Process eval dataset
    print(f"  - Tokenizing eval set (num_proc={preprocessing_num_proc})...")
    processed_eval = eval_dataset.map(
        preprocess_instruct,
        batched=True,
        num_proc=preprocessing_num_proc if preprocessing_num_proc > 1 else None,
        remove_columns=eval_dataset.column_names,
        desc="Tokenizing eval",
    )

    # Report stats
    if assistant_not_found_count[0] > 0:
        print(f"  - WARNING: Assistant marker not found in {assistant_not_found_count[0]} samples")
    if truncated_count[0] > 0:
        print(f"  - Truncated samples: {truncated_count[0]}")

    print(f"  - Train size: {len(processed_train):,}")
    print(f"  - Eval size: {len(processed_eval):,}")

    # -------------------------------------------------------------------------
    # 4. Load Model and Configure LoRA
    # -------------------------------------------------------------------------
    print(f"\n[4/5] Loading model: {model_id}")

    # QLoRA: 4-bit quantization config
    use_qlora = config.get("use_qlora", False)
    if use_qlora:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,          # Nested quantization for extra memory savings
            bnb_4bit_quant_type="nf4",               # NormalFloat4 datatype (recommended)
            bnb_4bit_compute_dtype=torch.bfloat16,   # Compute in bfloat16
        )
        print("  - QLoRA enabled: 4-bit NF4 quantization")
    else:
        bnb_config = None

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation=config.get("attn_implementation"),
        quantization_config=bnb_config,
    )

    # Prepare for k-bit training if using QLoRA
    if use_qlora:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.get("gradient_checkpointing", False),
        )

    print(f"  - Model dtype: {model.dtype}")
    _cfg = getattr(model.config, "text_config", model.config)
    print(f"  - Hidden size: {_cfg.hidden_size}")
    print(f"  - Num layers: {_cfg.num_hidden_layers}")

    # Configure LoRA
    print("\n  Configuring LoRA...")

    # Warning for QLoRA + init_from combination
    if use_qlora and args.init_from:
        print("  ⚠️  WARNING: Loading bf16-trained LoRA onto 4-bit base model.")
        print("     Quality may be affected. Consider training from scratch if issues arise.")

    if args.init_from:
        # Load existing LoRA adapter from CPT checkpoint
        print(f"  Loading LoRA adapter from: {args.init_from}")
        model = PeftModel.from_pretrained(model, args.init_from, is_trainable=True)
        peft_config = model.peft_config["default"]
    else:
        # Create new LoRA adapter
        peft_config = LoraConfig(
            r=config["lora_r"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            target_modules=config["lora_target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  - Rank (r): {peft_config.r}")
    print(f"  - Alpha: {peft_config.lora_alpha}")
    print(f"  - Target modules: {peft_config.target_modules}")
    print(f"  - Trainable params: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")

    # -------------------------------------------------------------------------
    # 5. Setup Trainer
    # -------------------------------------------------------------------------
    print("\n[5/5] Setting up trainer...")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config to checkpoint directory (include init_from)
    config["init_from"] = args.init_from
    config_path = output_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"  - Config saved to: {config_path}")

    # Data collator (dynamic padding to batch max length)
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        pad_to_multiple_of=8,
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        run_name=run_name,
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["grad_accum"],
        learning_rate=config["learning_rate"],
        logging_steps=config["logging_steps"],
        logging_first_step=True,
        warmup_ratio=config["warmup_ratio"],
        bf16=True,
        gradient_checkpointing=config["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        save_strategy="epoch",
        eval_strategy="steps",
        eval_steps=config["save_steps"],
        save_total_limit=3,
        load_best_model_at_end=False,
        report_to="none",
        ddp_find_unused_parameters=False,
        # DataLoader optimization (configurable for different server environments)
        dataloader_pin_memory=config.get("dataloader_pin_memory", True),
        dataloader_num_workers=config.get("dataloader_num_workers", 0),
        # torch.compile (GPU kernel optimization)
        torch_compile=config.get("torch_compile", False),
        torch_compile_backend="inductor" if config.get("torch_compile", False) else None,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=processed_train,
        eval_dataset=processed_eval,
        data_collator=data_collator,
    )

    print(f"  - Output dir: {output_dir}")
    print(f"  - Epochs: {config['epochs']}")
    print(f"  - Batch size: {config['batch_size']}")
    print(f"  - Gradient accumulation: {config['grad_accum']}")
    print(f"  - Effective batch size: {config['batch_size'] * config['grad_accum']}")
    print(f"  - Learning rate: {config['learning_rate']}")

    # -------------------------------------------------------------------------
    # Start Training
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60 + "\n")

    trainer.train()

    # -------------------------------------------------------------------------
    # Save Final Model
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Saving final model...")
    print("=" * 60)

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Remove intermediate checkpoint directories
    cleanup_checkpoints(output_dir)

    print(f"\nTraining complete! Model saved to: {output_dir}")


if __name__ == "__main__":
    main()
