"""
Continued pretraining of Qwen3-4B-Instruct with LoRA for metabolite domain adaptation.

This script performs domain adaptation using plain text data (no chat template).
Training objective: Next token prediction (Causal Language Modeling)

Usage:
    python src/llm/run_cpt.py
    python src/llm/run_cpt.py --learning_rate 1e-4 --epochs 2
    python src/llm/run_cpt.py --config src/llm/configs/custom.yaml

Requirements:
    pip install transformers datasets peft accelerate pyyaml
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import List, Dict, Tuple

import torch
from datasets import Dataset, DatasetDict
from dotenv import load_dotenv
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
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
# Data Loading
# =============================================================================

def load_cpt_data(
    data_dir: Path,
    eval_ratio: float = 0.01,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Load CPT data with per-file train/eval split.

    Args:
        data_dir: Directory containing compound_data.jsonl, pathway_data.jsonl, and reaction_data.jsonl
        eval_ratio: Ratio of data for eval split (default 0.01 = 1%)
        seed: Random seed for reproducibility

    Returns:
        Tuple of (train_samples, eval_samples)
    """
    random.seed(seed)

    compound_file = data_dir / "compound_data.jsonl"
    pathway_file = data_dir / "pathway_data.jsonl"
    reaction_file = data_dir / "reaction_data.jsonl"

    all_train = []
    all_eval = []
    stats = []

    for data_file in [compound_file, pathway_file, reaction_file]:
        if not data_file.exists():
            print(f"  WARNING: {data_file.name} not found, skipping...")
            continue

        # Load samples
        samples = []
        with open(data_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))

        if not samples:
            continue

        # Shuffle with seed
        random.shuffle(samples)

        # Split into train/eval
        split_idx = int(len(samples) * (1 - eval_ratio))
        train_samples = samples[:split_idx]
        eval_samples = samples[split_idx:]

        all_train.extend(train_samples)
        all_eval.extend(eval_samples)

        stats.append((data_file.name, len(train_samples), len(eval_samples)))

    # Shuffle combined datasets
    random.shuffle(all_train)
    random.shuffle(all_eval)

    # Print statistics
    print(f"\n  Data split (eval_ratio={eval_ratio}, seed={seed}):")
    for filename, train_count, eval_count in stats:
        print(f"    {filename}: train {train_count:,}, eval {eval_count:,}")
    print(f"    Total: train {len(all_train):,}, eval {len(all_eval):,}")

    return all_train, all_eval


# =============================================================================
# Configuration Loading
# =============================================================================

DEFAULT_CONFIG_PATH = Path(__file__).parent / "configs" / "cpt.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Build argparse parser with explicit type definitions."""
    parser = argparse.ArgumentParser(description="Continued pretraining with LoRA")

    # Config file
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH),
                        help="Path to config YAML file")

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

    # LoRA configuration
    parser.add_argument("--lora_r", type=int)
    parser.add_argument("--lora_alpha", type=int)
    parser.add_argument("--lora_dropout", type=float)

    return parser


# =============================================================================
# Main Training Function
# =============================================================================

def main():
    # Parse arguments (YAML defaults + CLI overrides)
    args, config = parse_args(DEFAULT_CONFIG_PATH, build_parser)

    # Setup environment
    setup_environment(config)

    # Generate run name
    run_name = generate_run_name("cpt", config["model_id"])

    # Output directory (CHECKPOINT_DIR env var, defaults to the project volume)
    output_dir = get_output_dir("cpt", run_name)

    print("=" * 60)
    print(f"Continued Pretraining for Metabolite Domain Adaptation ({config['model_id']})")
    print("=" * 60)

    print_config(config, run_name)

    # -------------------------------------------------------------------------
    # 1. Load Tokenizer
    # -------------------------------------------------------------------------
    model_id = config["model_id"]
    print(f"\n[1/6] Loading tokenizer: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
    )

    setup_pad_token(tokenizer)

    print(f"  - Vocab size: {tokenizer.vocab_size}")
    print(f"  - EOS token: {tokenizer.eos_token}")
    print(f"  - Pad token: {tokenizer.pad_token}")

    # -------------------------------------------------------------------------
    # 2. Load Dataset
    # -------------------------------------------------------------------------
    # .env takes priority (config path values removed)
    data_dir = Path(os.getenv("CPT_DATA_DIR", "data/llm/cpt"))
    print(f"\n[2/6] Loading dataset from: {data_dir}")

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory not found at {data_dir}. "
            "Run 'python src/llm/data/cpt/create_cpt_data.py' first."
        )

    # Load with per-file train/eval split
    eval_ratio = config.get("eval_ratio", 0.01)
    seed = config.get("seed", 42)
    train_samples, eval_samples = load_cpt_data(data_dir, eval_ratio=eval_ratio, seed=seed)

    if not train_samples:
        raise ValueError("No training samples found. Check data files.")

    # Convert to HuggingFace DatasetDict
    dataset = DatasetDict({
        "train": Dataset.from_list(train_samples),
        "test": Dataset.from_list(eval_samples),
    })

    print(f"\n  Sample text (first 200 chars):")
    print(f"  {dataset['train'][0]['text'][:200]}...")

    # -------------------------------------------------------------------------
    # 3. Tokenize Dataset
    # -------------------------------------------------------------------------
    print("\n[3/6] Tokenizing dataset...")

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=config["max_seq_length"],
            padding=False,
        )

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing",
    )

    print(f"  - Tokenized train size: {len(tokenized_dataset['train'])}")
    print(f"  - Tokenized eval size: {len(tokenized_dataset['test'])}")

    # -------------------------------------------------------------------------
    # 4. Load Model
    # -------------------------------------------------------------------------
    print(f"\n[4/6] Loading model: {model_id}")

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

    # -------------------------------------------------------------------------
    # 5. Configure LoRA
    # -------------------------------------------------------------------------
    print("\n[5/6] Configuring LoRA...")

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
    # 6. Setup Trainer
    # -------------------------------------------------------------------------
    print("\n[6/6] Setting up trainer...")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config to checkpoint directory
    config_path = output_dir / "configs.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"  - Config saved to: {config_path}")

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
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
        report_to="none",
        ddp_find_unused_parameters=False,
        dataloader_pin_memory=config.get("dataloader_pin_memory", True),
        dataloader_num_workers=config.get("dataloader_num_workers", 0),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"],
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
    # Save Final Model and Cleanup
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Saving final model and cleaning up...")
    print("=" * 60)

    # Save final adapter to output_dir (not in checkpoint subfolder)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Remove intermediate checkpoint directories
    cleanup_checkpoints(output_dir)

    print(f"\nTraining complete! Final model saved to: {output_dir}")


if __name__ == "__main__":
    main()
