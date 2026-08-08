"""
Inference script for metabolite description generation with single combination.

This script runs inference on multiple metabolites with one of 4 combinations:
1. base_no_rag: Base model (no LoRA) without RAG context
2. base_rag: Base model (no LoRA) with RAG context
3. cpt_no_rag: CPT model (with LoRA) without RAG context
4. cpt_rag: CPT model (with LoRA) with RAG context

Designed for SLURM array jobs - each job runs one combination.

Usage:
    # Single combination (for array jobs)
    python src/llm/run_describe_metabolites.py \\
        --kegg_ids C00430 C00031 C00307 \\
        --cpt_path checkpoints/cpt/cpt__Model__YYYYMMDD-HHMMSS \\
        --combination base_no_rag \\
        --output_dir results/describe_metabolites/run_20251225-123456

Requirements:
    pip install transformers peft accelerate qdrant-client
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from langsmith import traceable
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load environment variables for LangSmith
load_dotenv()

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.prompts import build_rag_prompt, build_no_rag_prompt

# Import RAG components
from rag.config import RAGConfig
from rag.context import RAGContextRetriever
from rag.batch import BatchRAGProcessor


# =============================================================================
# Configuration
# =============================================================================

# No default - cpt_path is required
DEFAULT_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"

# Set environment variables
import os
from pathlib import Path as _Path

HF_CACHE = os.environ.get(
    "HF_CACHE", str(_Path(__file__).resolve().parents[2] / ".cache" / "huggingface")
)
os.environ["HF_HOME"] = HF_CACHE
os.environ["HUGGINGFACE_HUB_CACHE"] = HF_CACHE


# =============================================================================
# Model Loading
# =============================================================================

@traceable(name="load_base_model", run_type="tool")
def load_base_model(model_id: str | None = None):
    """Load base model WITHOUT LoRA adapter. Returns (model, tokenizer, load_time_sec)."""
    model_id = model_id or DEFAULT_MODEL_ID
    start_time = time.time()

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    load_time = time.time() - start_time
    return model, tokenizer, load_time


@traceable(name="load_cpt_model", run_type="tool")
def load_cpt_model(cpt_path: Path, model_id: str | None = None):
    """Load base model WITH LoRA adapter (CPT finetuned). Returns (model, tokenizer, load_time_sec)."""
    model_id = model_id or DEFAULT_MODEL_ID
    start_time = time.time()

    # Load tokenizer from cpt path
    tokenizer = AutoTokenizer.from_pretrained(
        str(cpt_path),
        trust_remote_code=True,
    )

    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    # Load LoRA adapter
    model = PeftModel.from_pretrained(model, str(cpt_path))
    model.eval()

    load_time = time.time() - start_time
    return model, tokenizer, load_time


# =============================================================================
# KEGG ID Collection
# =============================================================================

def _collect_all_kegg_ids(client) -> list[str]:
    """
    Collect all KEGG IDs from the biochemical_compounds collection.

    Internal helper to consolidate common scroll logic.

    Args:
        client: QdrantClient instance

    Returns:
        List of all KEGG IDs
    """
    all_kegg_ids = []
    offset = None

    while True:
        result = client.scroll(
            collection_name="biochemical_compounds",
            limit=1000,
            offset=offset,
            with_payload=["kegg_id"],
            with_vectors=False
        )

        if not result[0]:
            break

        for point in result[0]:
            kegg_id = point.payload.get('kegg_id')
            if kegg_id and isinstance(kegg_id, str) and kegg_id.startswith('C'):
                all_kegg_ids.append(kegg_id)

        offset = result[1]
        if offset is None:
            break

    return all_kegg_ids


def sample_kegg_ids(
    rag_retriever: RAGContextRetriever,
    num_samples: int,
    random_seed: int = 42
) -> list[str]:
    """
    Randomly sample KEGG IDs from the biochemical_compounds collection.

    Args:
        rag_retriever: RAGContextRetriever instance with Qdrant client
        num_samples: Number of KEGG IDs to sample
        random_seed: Random seed for reproducibility

    Returns:
        List of sampled KEGG IDs
    """
    all_kegg_ids = _collect_all_kegg_ids(rag_retriever.client)

    if num_samples > len(all_kegg_ids):
        num_samples = len(all_kegg_ids)

    # Random sampling with fixed seed
    random.seed(random_seed)
    sampled_ids = random.sample(all_kegg_ids, num_samples)
    return sampled_ids


def get_all_kegg_ids(rag_retriever: RAGContextRetriever) -> list[str]:
    """
    Get all KEGG IDs from the biochemical_compounds collection.

    Args:
        rag_retriever: RAGContextRetriever instance with Qdrant client

    Returns:
        List of all KEGG IDs
    """
    return _collect_all_kegg_ids(rag_retriever.client)


# =============================================================================
# Generation
# =============================================================================

@traceable(name="llm_generation", run_type="llm")
def generate_response(
    model,
    tokenizer,
    messages: list[dict[str, str]],
    max_new_tokens: int = 512,
    temperature: float = 0.1,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
) -> str:
    """Generate response from messages list using chat template."""
    # Apply chat template with direct tokenization (single-pass optimization)
    max_len = min(getattr(tokenizer, 'model_max_length', 262144), 262144)
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        truncation=True,
        max_length=max_len,
    ).to(model.device)

    input_length = inputs['input_ids'].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0][input_length:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    return response.strip()


@traceable(name="llm_generation_batch", run_type="llm")
def generate_responses_batch(
    model,
    tokenizer,
    messages_list: list[list[dict[str, str]]],
    max_new_tokens: int = 512,
    temperature: float = 0.1,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
) -> list[str]:
    """Generate responses for multiple message lists in a single batch."""
    if not messages_list:
        return []

    max_len = min(getattr(tokenizer, 'model_max_length', 262144), 262144)

    # Tokenize all messages
    all_input_ids = []
    all_attention_masks = []

    for messages in messages_list:
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            truncation=True,
            max_length=max_len,
        )
        all_input_ids.append(encoded['input_ids'].squeeze(0))
        all_attention_masks.append(encoded['attention_mask'].squeeze(0))

    # Pad to same length (left padding for generation)
    max_input_len = max(ids.shape[0] for ids in all_input_ids)

    padded_input_ids = []
    padded_attention_masks = []
    input_lengths = []

    for input_ids, attention_mask in zip(all_input_ids, all_attention_masks):
        input_len = input_ids.shape[0]
        input_lengths.append(input_len)
        pad_len = max_input_len - input_len

        if pad_len > 0:
            # Left padding
            pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
            padding_ids = torch.full((pad_len,), pad_token_id, dtype=input_ids.dtype)
            padding_mask = torch.zeros(pad_len, dtype=attention_mask.dtype)

            padded_input_ids.append(torch.cat([padding_ids, input_ids]))
            padded_attention_masks.append(torch.cat([padding_mask, attention_mask]))
        else:
            padded_input_ids.append(input_ids)
            padded_attention_masks.append(attention_mask)

    # Stack into batch tensors
    batch_input_ids = torch.stack(padded_input_ids).to(model.device)
    batch_attention_mask = torch.stack(padded_attention_masks).to(model.device)

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            input_ids=batch_input_ids,
            attention_mask=batch_attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode each response (skip the padded input tokens)
    responses = []
    for i, output in enumerate(outputs):
        # Calculate where the generated tokens start (after padding + original input)
        pad_len = max_input_len - input_lengths[i]
        gen_start = max_input_len  # After all input tokens (padded to same length)
        generated_tokens = output[gen_start:]
        response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        responses.append(response.strip())

    return responses


# =============================================================================
# Batch Processing
# =============================================================================

def _process_single_kegg(
    kegg_id: str,
    input_met: dict,
    bio_emb: np.ndarray,
    chem_emb: np.ndarray,
    rag_retriever: RAGContextRetriever,
    config: dict,
    rag_type: str,
) -> dict | None:
    """Process one kegg_id with precomputed embeddings (for parallel execution)."""
    rag_start = time.time()

    rag_context = rag_retriever.get_full_context(
        kegg_id=kegg_id,
        input_metabolite=input_met,
        input_bio_emb=bio_emb,
        input_chem_emb=chem_emb,
        max_reaction_metabolites=config['max_reaction_metabolites'],
        max_pathways=config['max_pathways'],
        metabolites_per_pathway=config['metabolites_per_pathway'],
        bio_weight=config['bio_weight'],
        chem_weight=config['chem_weight'],
        duplicate_similarity_threshold=config['duplicate_similarity_threshold'],
    )

    rag_time = time.time() - rag_start

    # Build messages
    if rag_type == "no_rag":
        msgs = build_no_rag_prompt(input_met)
    else:
        if rag_context:
            msgs = build_rag_prompt(
                input_metabolite=rag_context['input_metabolite'],
                reaction_metabolites=rag_context['reaction_metabolites'],
                pathway_metabolites=rag_context['pathway_metabolites'],
            )
        else:
            msgs = build_no_rag_prompt(input_met)  # Fallback

    return {
        'kegg_id': kegg_id,
        'input_metabolite': input_met,
        'messages': msgs,
        'rag_retrieval_time': round(rag_time, 3),
    }


def run_single_combination(
    kegg_ids: list[str],
    cpt_path: Path,
    rag_retriever: RAGContextRetriever,
    output_dir: Path,
    config: dict,
    combination: str,
    rag_num_workers: int = 8,
) -> None:
    """
    Run inference for a single combination with optimized batch+parallel RAG retrieval.

    Args:
        kegg_ids: List of KEGG compound IDs
        cpt_path: Path to LoRA adapter directory
        rag_retriever: RAGContextRetriever instance
        output_dir: Output directory
        config: Configuration dict
        combination: One of "base_no_rag", "base_rag", "cpt_no_rag", "cpt_rag"
        rag_num_workers: Number of parallel workers for RAG retrieval
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse combination
    model_type, rag_type = combination.split("_", 1)  # "base_no_rag" -> ("base", "no_rag")

    # Save config (append combination info)
    config_with_combo = {**config, 'combination': combination, 'rag_num_workers': rag_num_workers}
    config_path = output_dir / f"config_{combination}.json"
    with open(config_path, "w") as f:
        json.dump(config_with_combo, f, indent=2)

    # Create BatchRAGProcessor and process function
    batch_processor = BatchRAGProcessor(
        retriever=rag_retriever,
        num_workers=rag_num_workers,
        embedding_batch_size=32,
        verbose=True,
    )

    process_fn = partial(
        _process_single_kegg,
        rag_retriever=rag_retriever,
        config=config,
        rag_type=rag_type,
    )

    # Run batch processing (Steps 1-3)
    prompt_data, timing = batch_processor.process_kegg_ids(
        kegg_ids=kegg_ids,
        process_fn=process_fn,
        show_progress=True,
    )

    if not prompt_data:
        print("ERROR: No valid metabolites found")
        return

    print(f"\nTotal RAG retrieval time: {timing['total']:.2f}s "
          f"(Step1: {timing['step1']:.2f}s, Step2: {timing['step2']:.2f}s, Step3: {timing['step3']:.2f}s)")

    # Free embedding models from GPU memory before loading LLM
    del rag_retriever
    torch.cuda.empty_cache()

    # Load model
    if model_type == "base":
        model, tokenizer, model_load_time = load_base_model()
    else:
        model, tokenizer, model_load_time = load_cpt_model(cpt_path)

    # Generate responses in batches
    output_file = output_dir / f"{combination}.jsonl"
    batch_size = config.get('inference_batch_size', 32)
    total_items = len(prompt_data)
    completed = 0

    with open(output_file, "w") as f:
        for batch_start in range(0, total_items, batch_size):
            batch_end = min(batch_start + batch_size, total_items)
            batch = prompt_data[batch_start:batch_end]
            batch_indices = list(range(batch_start, batch_end))

            # Progress indicator
            print(f"Generating {batch_start + 1}-{batch_end}/{total_items}")

            # Extract messages for batch
            messages_list = [d['messages'] for d in batch]

            gen_start = time.time()
            responses = generate_responses_batch(
                model=model,
                tokenizer=tokenizer,
                messages_list=messages_list,
                max_new_tokens=config['max_new_tokens'],
                temperature=config['temperature'],
                top_p=config['top_p'],
                repetition_penalty=config['repetition_penalty'],
            )
            gen_time = time.time() - gen_start
            per_item_time = gen_time / len(batch)

            # Write results
            for i, (data, response) in enumerate(zip(batch, responses)):
                global_idx = batch_start + i
                result = {
                    'kegg_id': data['kegg_id'],
                    'response': response,
                    'generation_time_sec': round(per_item_time, 3),
                    'is_warmup': global_idx == 0,
                    'rag_retrieval_time_sec': data.get('rag_retrieval_time') if rag_type == "rag" else 0,
                }

                # Write immediately for crash recovery
                f.write(json.dumps(result) + "\n")

                # Free messages from memory
                del data['messages']

            f.flush()
            completed += len(batch)

            print(f"  progress: {completed}/{total_items} "
                  f"(batch {gen_time:.1f}s, {per_item_time:.2f}s/item)")

    print(f"Saved {len(prompt_data)} results to {output_file}")


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run inference with 4 combinations (base/cpt × rag/no_rag)"
    )

    # Input IDs (mutually exclusive: kegg_ids or num_kegg_ids)
    parser.add_argument(
        "--kegg_ids",
        type=str,
        nargs="+",
        help="KEGG compound IDs (e.g., C00430 C00031 C00307)",
    )
    parser.add_argument(
        "--num_kegg_ids",
        type=int,
        help="Number of KEGG IDs to randomly sample from database",
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=42,
        help="Random seed for sampling (default: 42)",
    )

    # Model options
    parser.add_argument(
        "--cpt_path",
        type=str,
        required=True,
        help="Path to LoRA adapter directory (required)",
    )

    # RAG parameters
    parser.add_argument(
        "--max_reaction_metabolites",
        type=int,
        default=3,
        help="Max metabolites from reactions (default: 3)",
    )
    parser.add_argument(
        "--max_pathways",
        type=int,
        default=3,
        help="Max pathways to retrieve (default: 3)",
    )
    parser.add_argument(
        "--metabolites_per_pathway",
        type=int,
        default=1,
        help="Metabolites per pathway (default: 1)",
    )
    parser.add_argument(
        "--bio_weight",
        type=float,
        default=0.5,
        help="Weight for biological similarity (default: 0.5)",
    )
    parser.add_argument(
        "--chem_weight",
        type=float,
        default=0.5,
        help="Weight for chemical similarity (default: 0.5)",
    )
    parser.add_argument(
        "--duplicate_similarity_threshold",
        type=float,
        default=0.98,
        help="Threshold for duplicate detection (default: 0.98)",
    )

    # Generation parameters
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Maximum new tokens to generate (default: 512)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Sampling temperature (default: 0.1)",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Top-p sampling (default: 0.9)",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.2,
        help="Repetition penalty (default: 1.2)",
    )
    parser.add_argument(
        "--inference_batch_size",
        type=int,
        default=32,
        help="Batch size for LLM generation (default: 32)",
    )
    parser.add_argument(
        "--rag_num_workers",
        type=int,
        default=8,
        help="Number of parallel workers for RAG retrieval (default: 8)",
    )

    # Array job support
    parser.add_argument(
        "--combination",
        type=str,
        required=True,
        choices=["base_no_rag", "base_rag", "cpt_no_rag", "cpt_rag"],
        help="Which combination to run (for array jobs)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory (shared across array jobs)",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Validate: kegg_ids and num_kegg_ids are mutually exclusive
    if args.kegg_ids and args.num_kegg_ids:
        print("ERROR: Cannot use both --kegg_ids and --num_kegg_ids")
        sys.exit(1)

    # Use provided output directory
    output_dir = Path(args.output_dir)

    # Initialize RAG retriever first (needed for sampling)
    rag_retriever = RAGContextRetriever()

    # Get KEGG IDs (from args, by sampling, or all)
    if args.kegg_ids:
        kegg_ids = args.kegg_ids
        sampling_mode = "explicit"
    elif args.num_kegg_ids:
        kegg_ids = sample_kegg_ids(
            rag_retriever=rag_retriever,
            num_samples=args.num_kegg_ids,
            random_seed=args.random_seed,
        )
        sampling_mode = "sampled"
    else:
        # Neither provided: use all KEGG IDs
        kegg_ids = get_all_kegg_ids(rag_retriever)
        sampling_mode = "all"

    # Build config dict
    config = {
        'kegg_ids': kegg_ids,
        'sampling_mode': sampling_mode,
        'num_kegg_ids': args.num_kegg_ids,
        'random_seed': args.random_seed,
        'cpt_path': args.cpt_path,
        'max_reaction_metabolites': args.max_reaction_metabolites,
        'max_pathways': args.max_pathways,
        'metabolites_per_pathway': args.metabolites_per_pathway,
        'bio_weight': args.bio_weight,
        'chem_weight': args.chem_weight,
        'duplicate_similarity_threshold': args.duplicate_similarity_threshold,
        'max_new_tokens': args.max_new_tokens,
        'temperature': args.temperature,
        'top_p': args.top_p,
        'repetition_penalty': args.repetition_penalty,
        'inference_batch_size': args.inference_batch_size,
    }

    # Run single combination
    cpt_path = Path(args.cpt_path)
    run_single_combination(
        kegg_ids=kegg_ids,
        cpt_path=cpt_path,
        rag_retriever=rag_retriever,
        output_dir=output_dir,
        config=config,
        combination=args.combination,
        rag_num_workers=args.rag_num_workers,
    )


if __name__ == "__main__":
    main()
