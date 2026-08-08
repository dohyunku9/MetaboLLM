"""
Common utilities for LLM training scripts.

This module contains shared functions used across run_cpt.py and run_instruct.py.
"""

import argparse
import os
import shutil
from datetime import datetime
from pathlib import Path

import yaml


# =============================================================================
# Configuration Helpers
# =============================================================================

def str2bool(value: str) -> bool:
    """Convert string to boolean for argparse."""
    if value.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif value.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError(f"Boolean value expected, got {value}")


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


_REPO_ROOT = Path(__file__).resolve().parents[2]
SCRATCH_CACHE = str(_REPO_ROOT / ".cache" / "huggingface")
CHECKPOINT_ROOT = str(_REPO_ROOT / "checkpoints")


def setup_environment(config: dict):
    """Set up environment variables. .env values take priority over config."""
    # HF cache paths from .env. Point HF_CACHE at a large scratch volume:
    # model weights are far too big for a typical home quota.
    hf_cache = os.getenv("HF_CACHE", SCRATCH_CACHE)
    hf_datasets_cache = os.getenv("HF_DATASETS_CACHE", f"{SCRATCH_CACHE}/datasets")

    os.environ["HF_HOME"] = hf_cache
    os.environ["HUGGINGFACE_HUB_CACHE"] = hf_cache
    os.environ["HF_DATASETS_CACHE"] = hf_datasets_cache


def get_output_dir(stage: str, run_name: str) -> Path:
    """
    Resolve the checkpoint output directory for a training stage.

    Checkpoints go to the project volume (not the repo) since adapters are
    large and the home quota is tight.

    Args:
        stage: "cpt" or "instruct".
        run_name: Run name from generate_run_name().
    """
    return Path(os.getenv("CHECKPOINT_DIR", CHECKPOINT_ROOT)) / stage / run_name


def parse_args(default_config_path: Path, build_parser_fn) -> tuple[argparse.Namespace, dict]:
    """
    Parse arguments with YAML defaults and CLI overrides.

    Args:
        default_config_path: Path to the default YAML config file.
        build_parser_fn: Function that builds the argparse.ArgumentParser.

    Returns:
        Tuple of (parsed args namespace, config dict with final values).
    """
    # Step 1: Parse --config first
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=str(default_config_path))
    pre_args, _ = pre_parser.parse_known_args()

    # Step 2: Load YAML config
    config = load_config(Path(pre_args.config))

    # Step 3: Build parser and set YAML values as defaults
    parser = build_parser_fn()
    parser.set_defaults(**config)

    # Step 4: Parse (CLI overrides YAML)
    args = parser.parse_args()

    # Step 5: Update config dict with final values
    for key in config:
        if hasattr(args, key):
            config[key] = getattr(args, key)

    return args, config


# =============================================================================
# Checkpoint Helpers
# =============================================================================

def find_latest_checkpoint(resume_dir: Path) -> Path | None:
    """Find the latest checkpoint in the resume directory."""
    checkpoints = list(resume_dir.glob("checkpoint-*"))
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda x: int(x.name.split("-")[-1]))
    return checkpoints[-1]


def cleanup_checkpoints(output_dir: Path):
    """Delete all checkpoint-* directories after training."""
    for checkpoint in output_dir.glob("checkpoint-*"):
        print(f"  Removing intermediate checkpoint: {checkpoint}")
        shutil.rmtree(checkpoint)


# =============================================================================
# Logging Helpers
# =============================================================================

def print_config(config: dict, run_name: str):
    """Print configuration summary."""
    print("\n" + "=" * 60)
    print("CONFIGURATION")
    print("=" * 60)
    print(f"Run name: {run_name}")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("=" * 60 + "\n")


def setup_pad_token(tokenizer) -> None:
    """
    Set pad_token for tokenizers that don't have one.

    Priority:
    1. Already set -> do nothing (Qwen, Gemma)
    2. Llama-style <|finetune_right_pad_id|> -> use it
    3. Fallback -> eos_token
    """
    if tokenizer.pad_token is not None:
        return

    finetune_pad = "<|finetune_right_pad_id|>"
    if finetune_pad in tokenizer.get_vocab():
        tokenizer.pad_token = finetune_pad
    else:
        tokenizer.pad_token = tokenizer.eos_token


def generate_run_name(prefix: str, model_id: str) -> str:
    """
    Generate a run name with model ID and timestamp.

    Args:
        prefix: Prefix for the run name (e.g., "cpt", "instruct").
        model_id: HuggingFace model ID (e.g., "Qwen/Qwen3-4B-Instruct-2507").

    Returns:
        Run name in format "{prefix}__{model_tag}__{YYYYMMDD-HHMMSS}".
    """
    model_tag = model_id.replace("/", "_")
    return f"{prefix}__{model_tag}__{datetime.now().strftime('%Y%m%d-%H%M%S')}"
