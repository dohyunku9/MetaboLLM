"""
Run the RAG pipeline over a table of metabolites.

Reads a parquet file or a benchmark JSONL containing metabolite IDs (kegg, hmdb,
pubchem), runs the RAG pipeline for each row using ID priority
(KEGG > HMDB > PubChem), and adds the generated_answer as a new column. Original
indices are preserved.

Usage:
    python src/rag/generate_descriptions.py --input data.parquet --output results.parquet
    python src/rag/generate_descriptions.py \
        --input data/llm/instruct/Description_generation/test/structure_rich_metabolite_description.jsonl \
        --jsonl-output out.jsonl --output out.parquet
"""

import argparse
import json
import time
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import Optional, List, Dict

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Import from rag
from rag import RAGConfig, RAGContextRetriever
from rag.prompts import build_rag_prompt, build_no_rag_prompt

try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    print("Warning: peft library not available. LoRA adapters will not be supported.")


def append_jsonl(filepath: Path, record: dict) -> None:
    """Append a single record to a JSONL file (creating parent dirs)."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def count_jsonl_lines(filepath: Path) -> int:
    """Count non-empty lines already written to an eval JSONL (for position-based resume).

    Resume is positional, not id-based: the input may legitimately repeat the same
    id (and even the same id+variant) across samples, so de-duping by id would
    silently drop rows. Each processed row appends exactly one line in input order,
    so the line count is the number of rows already done.
    """
    if not filepath.exists():
        return 0
    n = 0
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def get_valid_id_for_row(row, context_retriever):
    """
    Get valid ID from row with DB validation, supporting list fields.
    Priority: KEGG > HMDB > PubChem
    
    For each priority level:
    - If field is a list, iterate through elements
    - If field is a single value, check that value
    - Validate against DB using context_retriever.get_metabolite()
    - Return first valid ID found
    - If none valid at this level, move to next priority
    
    Args:
        row: DataFrame row with ID columns (kegg, hmdb, pubchem)
        context_retriever: RAGContextRetriever instance for DB validation
    
    Returns:
        tuple: (id_type, id_value) or (None, None) if no valid ID found
    """
    # Helper function to normalize and validate a single ID value
    def normalize_and_check(id_type, id_value):
        """Normalize ID value and check if it exists in DB."""
        # Skip invalid values
        if pd.isna(id_value) or id_value in [None, '', 'None', 'NaN']:
            return None
        
        # Convert to string and normalize
        if id_type == 'pubchem_id':
            # PubChem IDs are typically integers
            try:
                normalized = str(int(float(id_value)))
            except (ValueError, TypeError):
                normalized = str(id_value)
        else:
            normalized = str(id_value)
        
        # Validate against database
        kwargs = {id_type: normalized}
        metabolite = context_retriever.get_metabolite(**kwargs)
        
        if metabolite is not None:
            return normalized
        return None
    
    # Helper function to check a field (handles both single values and lists)
    def check_field(field_name, id_type):
        """Check a field value (single or list) and return first valid ID."""
        field_value = row.get(field_name)
        
        # Check if it's a list or numpy array first (before pd.isna check)
        if isinstance(field_value, (list, np.ndarray)):
            # Iterate through list/array elements
            for element in field_value:
                valid_id = normalize_and_check(id_type, element)
                if valid_id is not None:
                    return valid_id
            return None
        
        # For scalar values, check if it's null/invalid
        if pd.isna(field_value) or field_value in [None, '', 'None', 'NaN']:
            return None
        
        # Single value - validate it
        valid_id = normalize_and_check(id_type, field_value)
        if valid_id is not None:
            return valid_id
        
        return None
    
    # Check priority: KEGG > HMDB > PubChem
    # Accept both bare ('kegg') and suffixed ('kegg_id') column names, so that
    # graph inputs (data/dataset/case{N}/) and the benchmark description tasks
    # (data/llm/instruct/) can both be read without a rename step.
    # Check KEGG first
    kegg_id = check_field('kegg', 'kegg_id') or check_field('kegg_id', 'kegg_id')
    if kegg_id is not None:
        return 'kegg_id', kegg_id

    # Check HMDB second
    hmdb_id = check_field('hmdb', 'hmdb_id') or check_field('hmdb_id', 'hmdb_id')
    if hmdb_id is not None:
        return 'hmdb_id', hmdb_id

    # Check PubChem last
    pubchem_id = check_field('pubchem', 'pubchem_id') or check_field('pubchem_id', 'pubchem_id')
    if pubchem_id is not None:
        return 'pubchem_id', pubchem_id

    return None, None


class LLMGenerator:
    """
    Simple LLM generator for answer generation.
    
    Handles LLM model loading (with optional LoRA adapter) and text generation.
    Prompt building is handled separately by rag.prompts.
    """
    
    def __init__(self, config: RAGConfig):
        """
        Initialize LLMGenerator.
        
        Args:
            config: RAGConfig instance (for llm_model_name, device, adapter_path, checkpoint_base_dir)
        """
        self.config = config
        self.device = config.device
        
        self.tokenizer = None
        self.model = None
        self.is_loaded = False
    
    def load_model(self):
        """Load the Qwen LLM model (with optional LoRA adapter)."""
        if self.is_loaded:
            return
        
        use_adapter = self.config.adapter_path is not None
        
        if use_adapter:
            if not PEFT_AVAILABLE:
                raise ImportError("peft library is required for LoRA adapters. Install with: pip install peft")
            
            adapter_full_path = self.config.resolve_adapter()
            print(f"\nLoading Qwen model with LoRA adapter...")
            print(f"  Base model: {self.config.llm_model_name}")
            print(f"  Adapter: {adapter_full_path}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(adapter_full_path),
                trust_remote_code=True
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.llm_model_name,
                dtype=torch.bfloat16 if self.device == 'cuda' else torch.float32,  # Use 'dtype' instead of 'torch_dtype'
                device_map="auto" if self.device == 'cuda' else None,
                trust_remote_code=True
            )
            
            self.model = PeftModel.from_pretrained(self.model, str(adapter_full_path))
            self.model.eval()
            
            print("✓ Qwen model with LoRA adapter loaded")
        else:
            print(f"\nLoading base Qwen model: {self.config.llm_model_name}...")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.llm_model_name,
                trust_remote_code=True
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.llm_model_name,
                dtype=torch.bfloat16 if self.device == 'cuda' else torch.float32,  # Use 'dtype' instead of 'torch_dtype'
                device_map="auto" if self.device == 'cuda' else None,
                trust_remote_code=True
            )
            
            if self.device == 'cpu':
                self.model = self.model.to(self.device)
            
            print("✓ Base Qwen model loaded")
        
        self.is_loaded = True
    
    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.1,
        top_p: float = 0.9,
        repetition_penalty: float = 1.2,
        no_think: bool = False
    ) -> str:
        """
        Generate answer from pre-built messages.

        Args:
            messages: List of message dicts from build_rag_prompt or build_no_rag_prompt
            max_new_tokens: Maximum new tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            repetition_penalty: Repetition penalty
            no_think: Suppress chain-of-thought for thinking models (Qwen3, II-Medical).
                Passes enable_thinking=False (honored by Qwen3); for templates that
                ignore it (e.g. II-Medical) falls back to prefilling an empty
                <think></think> block so the model goes straight to the answer.

        Returns:
            Generated answer string
        """
        if not self.is_loaded:
            self.load_model()

        template_kwargs = {"enable_thinking": False} if no_think else {}
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs
        )
        if no_think and "<think>" not in prompt:
            # Template did not insert a think block (e.g. II-Medical ignores
            # enable_thinking) -> manually prefill an empty, closed one.
            prompt += "<think>\n\n</think>\n\n"
        
        max_len = min(self.tokenizer.model_max_length, 262144)
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_len,
            padding=False
        ).to(self.device)
        
        input_length = inputs['input_ids'].shape[1]
        
        # Decoding strategy: temperature == 0 => greedy (deterministic).
        # Mirror the eval client (clients/huggingface.py): only pass sampling
        # kwargs when actually sampling, so greedy runs cleanly without warnings.
        do_sample = temperature > 0
        gen_kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
        )
        if do_sample:
            gen_kwargs.update(
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )

        with torch.no_grad():
            outputs = self.model.generate(**gen_kwargs)
        
        generated_tokens = outputs[0][input_length:]
        answer = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        return answer.strip()


def run_pipeline_on_parquet(
    input_path: str,
    output_path: str = None,
    max_reaction_metabolites: int = 5,
    max_reactions_per_metabolite: int = 5,
    max_pathways: int = 4,
    metabolites_per_pathway: int = 2,
    bio_weight: float = 0.5,
    chem_weight: float = 0.5,
    duplicate_similarity_threshold: float = 0.98,
    use_rag: bool = True,
    adapter_path: str = None,
    llm_model_name: str = "Qwen/Qwen3-4B-Instruct-2507",
    verbose: bool = True,
    checkpoint_every: int = 10,
    jsonl_output: str = None,
    temperature: float = 0.1,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
    no_think: bool = False,
):
    """
    Run RAG pipeline on each row of an input table (parquet or benchmark JSONL).

    Args:
        input_path: Path to the input .parquet or .jsonl file
        output_path: Path to output parquet file (default: input_results.parquet)
        max_reaction_metabolites: Max metabolites from reactions
        max_reactions_per_metabolite: Max reaction texts per metabolite
        max_pathways: Max pathways to select
        metabolites_per_pathway: Metabolites per pathway
        bio_weight: Weight for biological similarity
        chem_weight: Weight for chemical similarity
        duplicate_similarity_threshold: Skip metabolites above this similarity
        use_rag: Whether to include RAG context in generation (default: True)
        adapter_path: Optional LoRA adapter -- Hub repo id, absolute path, or a
            path relative to checkpoint_base_dir (see RAGConfig.resolve_adapter)
        llm_model_name: HuggingFace base model id to load (default: Qwen/Qwen3-4B-Instruct-2507).
            For a fine-tuned model, set the adapter base model here and pass adapter_path.
        verbose: If True, print detailed progress messages. If False, only show tqdm progress bar.
        checkpoint_every: Save checkpoint every N rows (default: 10). Set to 0 to disable.
        jsonl_output: Optional path. If set, write one eval-format record per row
            (ground_truth + llm_response + traceability fields) and resume by
            skipping ids already present in the file. ground_truth and variant are
            read inline from the input row (the gpt5mini-derived driver carries them).

    Returns:
        DataFrame with added 'generated_answer' column
    """
    # Helper function for conditional printing
    def vprint(*args, **kwargs):
        if verbose:
            print(*args, **kwargs)
    
    # Set default output path
    if output_path is None:
        input_stem = Path(input_path).stem
        output_path = Path(input_path).parent / f"{input_stem}_results.parquet"
    
    output_path = Path(output_path)
    checkpoint_path = output_path.with_suffix('.checkpoint.parquet')

    # Eval-format JSONL output setup (optional). Positional resume: skip the first
    # N input rows already written (one line per processed row, in input order).
    jsonl_path = Path(jsonl_output) if jsonl_output else None
    jsonl_done = 0
    if jsonl_path is not None:
        jsonl_done = count_jsonl_lines(jsonl_path)
        if jsonl_done:
            vprint(f"JSONL resume: {jsonl_done} rows already written, skipping first {jsonl_done}")

    # Read the input table. Parquet carries flat columns already; the benchmark
    # ships as JSONL with the reference description inside the assistant turn, so
    # hoist it to a `ground_truth` column and keep only the fields used below --
    # `messages` would otherwise be carried into the output parquet.
    vprint(f"Reading input file: {input_path}")
    if Path(input_path).suffix == ".jsonl":
        df = pd.read_json(input_path, lines=True)
        if "ground_truth" not in df.columns:
            df["ground_truth"] = [
                next((m["content"] for m in msgs if m["role"] == "assistant"), None)
                for msgs in df["messages"]
            ]
        df = df[[c for c in ("kegg_id", "hmdb_id", "pubchem_id", "variant", "ground_truth")
                 if c in df.columns]]
    else:
        df = pd.read_parquet(input_path)
    vprint(f"Loaded {len(df)} rows")
    vprint(f"Columns: {list(df.columns)}")
    
    # Check for existing checkpoint to resume from
    start_idx = 0
    generated_answers = [None] * len(df)
    
    if checkpoint_path.exists():
        vprint(f"\n✓ Found checkpoint file: {checkpoint_path}")
        checkpoint_df = pd.read_parquet(checkpoint_path)
        
        # Restore progress from checkpoint (use integer position)
        for i in range(len(checkpoint_df)):
            answer = checkpoint_df.iloc[i].get('generated_answer')
            if pd.notna(answer):
                generated_answers[i] = answer
                start_idx = i + 1
        
        vprint(f"✓ Resuming from row {start_idx} (already processed {start_idx} rows)")
    
    # Initialize components
    vprint("\nInitializing RAG Pipeline...")
    
    # Create config
    config = RAGConfig(
        max_reaction_metabolites=max_reaction_metabolites,
        max_reactions_per_metabolite=max_reactions_per_metabolite,
        max_pathways=max_pathways,
        metabolites_per_pathway=metabolites_per_pathway,
        bio_weight=bio_weight,
        chem_weight=chem_weight,
        duplicate_similarity_threshold=duplicate_similarity_threshold,
        adapter_path=adapter_path,
        llm_model_name=llm_model_name
    )
    
    # Initialize RAG context retriever (handles Steps 1-3)
    context_retriever = RAGContextRetriever(config=config)
    vprint("✓ RAG Context Retriever initialized")
    
    # Initialize LLM generator
    llm_generator = LLMGenerator(config=config)
    llm_generator.load_model()
    
    vprint("\n✓ RAG Pipeline initialized successfully!")
    
    # Process each row
    vprint("\nProcessing rows...")
    processed_count = 0
    
    for idx, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc="Processing")):
        # Skip already processed rows (parquet checkpoint or JSONL positional resume)
        if idx < start_idx or (jsonl_path is not None and idx < jsonl_done):
            continue

        # Get valid ID with DB validation (handles lists)
        id_type, id_value = get_valid_id_for_row(row, context_retriever)

        if id_type is None:
            vprint(f"\n⚠ Row {idx}: No valid ID found in database, skipping...")
            generated_answers[idx] = None
            processed_count += 1
        else:
            vprint(f"\n--- Row {idx}: Using {id_type}={id_value} ---")

            try:
                # Get RAG context (ID already validated, so this should succeed)
                context = context_retriever.get_full_context(**{id_type: id_value})

                # Per-row prompt variant carried from the input
                # (base/v1/v2 per metabolite).
                row_variant = row.get("variant") if "variant" in row else None
                if row_variant is None or (np.isscalar(row_variant) and pd.isna(row_variant)):
                    row_variant = "base"

                # Build prompt using prompts.py
                if use_rag:
                    messages = build_rag_prompt(
                        input_metabolite=context['input_metabolite'],
                        reaction_metabolites=context['reaction_metabolites'],
                        pathway_metabolites=context['pathway_metabolites'],
                        variant=row_variant
                    )
                else:
                    messages = build_no_rag_prompt(
                        input_metabolite=context['input_metabolite'],
                        variant=row_variant
                    )

                # Generate answer with LLM
                gen_start = time.time()
                answer = llm_generator.generate(
                    messages,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    no_think=no_think,
                )
                gen_time = round(time.time() - gen_start, 3)
                generated_answers[idx] = answer

                # Write eval-format record (ground_truth + llm_response) for analysis.
                # ground_truth/variant come inline from the input row (no join).
                if jsonl_path is not None:
                    ground_truth = row.get("ground_truth") if "ground_truth" in row else None
                    if ground_truth is not None and np.isscalar(ground_truth) and pd.isna(ground_truth):
                        ground_truth = None
                    record = {
                        id_type: id_value,
                        "rag_mode": bool(use_rag),
                        "variant": row_variant,
                        "messages": list(messages) + [{"role": "assistant", "content": answer}],
                        "task_name": "description_rag" if use_rag else "description_no_rag",
                        "format": "long_answer",
                        "ground_truth": ground_truth,
                        "llm_response": answer,
                        "model_id": config.llm_model_name,
                        "model_type": "instruct" if adapter_path else "base",
                        "backend": "huggingface",
                        "checkpoint_path": adapter_path,
                        "generation_time_sec": gen_time,
                        "word_count": len(answer.split()),
                        "usage": None,
                    }
                    append_jsonl(jsonl_path, record)

            except Exception as e:
                vprint(f"✗ Row {idx}: Exception - {str(e)}")
                generated_answers[idx] = f"EXCEPTION: {str(e)}"

            processed_count += 1
        
        # Save checkpoint periodically
        if checkpoint_every > 0 and processed_count % checkpoint_every == 0:
            df_checkpoint = df.copy()
            df_checkpoint['generated_answer'] = generated_answers
            df_checkpoint.to_parquet(checkpoint_path, index=True)
            vprint(f"\n💾 Checkpoint saved at row {idx} ({checkpoint_path})")
    
    # Add results to dataframe
    df['generated_answer'] = generated_answers

    # Save final results
    vprint(f"\nSaving results to: {output_path}")
    df.to_parquet(output_path, index=True)
    
    # Remove checkpoint file after successful completion
    if checkpoint_path.exists():
        checkpoint_path.unlink()
        vprint(f"✓ Removed checkpoint file: {checkpoint_path}")
    
    vprint(f"\n✓ Processing complete! {len(df)} rows processed.")
    
    return df


def main():
    # Reproducibility: greedy decoding (--temperature 0) removes the RNG draw itself,
    # but these also avoid non-deterministic CUDA kernel selection so reruns of the
    # same config produce identical generated_answer text (and thus identical
    # downstream embedding_topk graph structure). warn_only=True because some
    # attention ops have no deterministic CUDA implementation (see
    # MetaboLLM/src/models/comparison/train_ft.py:119-121 for the same rationale).
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    parser = argparse.ArgumentParser(
        description="Run RAG Pipeline on Parquet DataFrame"
    )
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='Path to the input .parquet or benchmark .jsonl file'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Path to output parquet file (default: input_results.parquet)'
    )
    parser.add_argument(
        '--max-reaction-metabolites',
        type=int,
        default=3,
        help='Max metabolites from reactions (default: 3, matches RAGConfig)'
    )
    parser.add_argument(
        '--max-reactions-per-metabolite',
        type=int,
        default=5,
        help='Max reaction texts per metabolite (default: 5)'
    )
    parser.add_argument(
        '--max-pathways',
        type=int,
        default=3,
        help='Max pathways to select (default: 3, matches RAGConfig)'
    )
    parser.add_argument(
        '--metabolites-per-pathway',
        type=int,
        default=1,
        help='Metabolites per pathway (default: 1, matches RAGConfig)'
    )
    parser.add_argument(
        '--bio-weight',
        type=float,
        default=0.5,
        help='Weight for biological similarity (default: 0.5)'
    )
    parser.add_argument(
        '--chem-weight',
        type=float,
        default=0.5,
        help='Weight for chemical similarity (default: 0.5)'
    )
    parser.add_argument(
        '--duplicate-threshold',
        type=float,
        default=0.98,
        help='Duplicate similarity threshold (default: 0.98)'
    )
    parser.add_argument(
        '--no-rag',
        action='store_true',
        default=False,
        help='Disable RAG context (only use input metabolite, default: False)'
    )
    parser.add_argument(
        '--adapter-path',
        type=str,
        default=None,
        help='LoRA adapter: a Hub repo id (e.g., MetaboLLM/MetaboLLM-Qwen3-4B), an absolute '
             'path, or a path relative to checkpoint_base_dir (e.g., instruct/qwen3-instruct-20260103-144544)'
    )
    parser.add_argument(
        '--llm-model-name',
        type=str,
        default='Qwen/Qwen3-4B-Instruct-2507',
        help='HuggingFace base model id to generate with (default: Qwen/Qwen3-4B-Instruct-2507). '
             'For a fine-tuned model, set this to the adapter base model and pass --adapter-path.'
    )
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        default=False,
        help='Suppress all output except tqdm progress bar (default: False)'
    )
    parser.add_argument(
        '--checkpoint-every',
        type=int,
        default=10,
        help='Save checkpoint every N rows (default: 10). Set to 0 to disable.'
    )
    parser.add_argument(
        '--jsonl-output',
        type=str,
        default=None,
        help='Optional path to write one eval-format JSONL record per row '
             '(ground_truth + llm_response + traceability fields). ground_truth '
             'and variant are read inline from the input row. Resumes by id.'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.1,
        help='Decoding temperature. 0 => greedy/deterministic (do_sample=False, '
             'no top_p/repetition_penalty). >0 => sampling (default: 0.1).'
    )
    parser.add_argument(
        '--no-think',
        action='store_true',
        default=False,
        help='Suppress chain-of-thought for thinking models (Qwen3, II-Medical): '
             'enable_thinking=False + empty <think></think> prefill fallback. '
             'Use for base thinking models so the answer fits in max_new_tokens.'
    )

    args = parser.parse_args()

    run_pipeline_on_parquet(
        input_path=args.input,
        output_path=args.output,
        max_reaction_metabolites=args.max_reaction_metabolites,
        max_reactions_per_metabolite=args.max_reactions_per_metabolite,
        max_pathways=args.max_pathways,
        metabolites_per_pathway=args.metabolites_per_pathway,
        bio_weight=args.bio_weight,
        chem_weight=args.chem_weight,
        duplicate_similarity_threshold=args.duplicate_threshold,
        use_rag=not args.no_rag,
        adapter_path=args.adapter_path,
        llm_model_name=args.llm_model_name,
        verbose=not args.quiet,
        checkpoint_every=args.checkpoint_every,
        jsonl_output=args.jsonl_output,
        temperature=args.temperature,
        no_think=args.no_think,
    )


if __name__ == "__main__":
    main()
