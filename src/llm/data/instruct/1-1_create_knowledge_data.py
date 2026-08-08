"""
Knowledge task data generation script for Metabolite LLM evaluation.

Generates train/test split evaluation data for 5 knowledge tasks:
- name → formula (Short, MCQA)
- formula → name (MCQA)
- metabolite → pathway (MCQA)
- pathway → metabolite (MCQA)

Generates 200 train + 200 test samples per task (total 1,000 train + 1,000 test).

Data Quality Filtering:
1. pathway_to_metabolite: Filters metabolites appearing in >MAX_PATHWAYS (20)
   pathways - these are too general and don't test pathway-specific knowledge.
   Distractors must be pathway-disjoint (not share ANY pathway with correct answer).
2. metabolite_to_pathway: Filters trivial pairs where compound name appears
   as substring in pathway name (solvable by string matching).

Understanding tasks (pathway/compound descriptions) are handled separately.
See 1-2_create_understanding_data.py for those tasks.

Usage:
    python src/llm/data/instruct/1-1_create_knowledge_data.py
"""

import os
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

# Import prompt templates
from llm.data.instruct.user_prompt import (
    FORMULA_MCQA_TEMPLATES,
    FORMULA_SHORT_TEMPLATES,
    NAME_MCQA_TEMPLATES,
    METABOLITE_PATHWAY_MCQA_TEMPLATES,
    PATHWAY_METABOLITE_MCQA_TEMPLATES,
)
# Import shared utilities
from llm.data.instruct.utils import (
    clean_text,
    get_text_content,
    flatten_ids,
    get_primary_name,
    get_primary_name_with_source,
    create_sample,
    save_samples,
    is_trivial_pathway_match,
    is_lipid_compound,
    is_lipid_pathway,
    split_by_lipid_ratio,
    MCQA_LABELS,
    format_mcqa_options,
)

# =============================================================================
# Load environment variables
# =============================================================================
load_dotenv()

# =============================================================================
# Path Configuration (from .env)
# =============================================================================
DATA_DIR = Path(os.getenv(
    "METABOLITE_DATA_DIR",
    "data"
))
COMPOUNDS_FILE = Path(os.getenv(
    "COMPOUNDS_FILE",
    str(DATA_DIR / "metabolite_db/combined_compounds.parquet")
))
PATHWAYS_FILE = Path(os.getenv(
    "PATHWAYS_FILE",
    str(DATA_DIR / "metabolite_db/combined_pathways.parquet")
))
OUTPUT_DIR = Path(os.getenv(
    "INSTRUCT_DATA_DIR",
    str(DATA_DIR / "llm/instruct")
))

MAX_PATHWAYS = 20  # Exclude metabolites appearing in >20 pathways (too general)

# =============================================================================
# Formula Similarity (for MCQA distractors)
# =============================================================================

def parse_formula(formula: str) -> dict:
    """Parse chemical formula to element counts. e.g., 'C6H12O6' -> {'C':6, 'H':12, 'O':6}"""
    if not formula or not isinstance(formula, str):
        return {}
    pattern = r'([A-Z][a-z]?)(\d*)'
    matches = re.findall(pattern, formula)
    result = {}
    for element, count in matches:
        if element:
            result[element] = result.get(element, 0) + (int(count) if count else 1)
    return result


def formula_jaccard_parsed(p1: dict, p2: dict) -> float:
    """Calculate Jaccard similarity between two parsed formulas."""
    if not p1 or not p2:
        return 0.0
    all_elements = set(p1.keys()) | set(p2.keys())
    intersection = sum(min(p1.get(e, 0), p2.get(e, 0)) for e in all_elements)
    union = sum(max(p1.get(e, 0), p2.get(e, 0)) for e in all_elements)
    return intersection / union if union > 0 else 0.0


def formula_jaccard(f1: str, f2: str) -> float:
    """Calculate Jaccard similarity between two formulas."""
    return formula_jaccard_parsed(parse_formula(f1), parse_formula(f2))


# =============================================================================
# Index Building
# =============================================================================

def build_similarity_index(df: pd.DataFrame, sample_size: int = 2000) -> tuple:
    """
    Pre-compute formula similarity index for fast distractor lookup.

    Returns:
        - compound_data: list of (idx, name, formula, smiles, parsed_formula, name_source)
        - similar_pairs: dict mapping idx -> list of (similarity, other_idx) sorted desc
    """
    # Extract compound data
    compound_data = []
    for idx, row in df.iterrows():
        name, name_source = get_primary_name_with_source(row)
        formula = get_text_content(row.get('formula', ''))
        smiles = get_text_content(row.get('smiles', ''))
        if name and formula:
            parsed = parse_formula(formula)
            compound_data.append((idx, name, formula, smiles, parsed, name_source))

    # For efficiency, pre-compute similar compounds for each
    # Use sampling if dataset is too large
    similar_pairs = {}
    n = len(compound_data)

    if n > sample_size:
        # Sample-based approach: for each compound, compare against random sample
        for i, (idx, name, formula, smiles, parsed, name_source) in enumerate(tqdm(compound_data, desc="Similarity Index")):
            # Sample random compounds to compare
            sample_indices = random.sample(range(n), min(sample_size, n))
            similarities = []
            for j in sample_indices:
                if i == j:
                    continue
                other_idx, other_name, other_formula, other_smiles, other_parsed, _ = compound_data[j]
                # Skip same SMILES
                if smiles and smiles == other_smiles:
                    continue
                sim = formula_jaccard_parsed(parsed, other_parsed)
                if sim > 0.3:  # Only keep reasonably similar
                    similarities.append((sim, j))
            # Sort by similarity descending and keep top 20
            similarities.sort(key=lambda x: x[0], reverse=True)
            similar_pairs[i] = similarities[:20]
    else:
        # Full pairwise comparison for smaller datasets
        for i, (idx, name, formula, smiles, parsed, name_source) in enumerate(tqdm(compound_data, desc="Similarity Index")):
            similarities = []
            for j, (other_idx, other_name, other_formula, other_smiles, other_parsed, _) in enumerate(compound_data):
                if i == j:
                    continue
                if smiles and smiles == other_smiles:
                    continue
                sim = formula_jaccard_parsed(parsed, other_parsed)
                if sim > 0.3:
                    similarities.append((sim, j))
            similarities.sort(key=lambda x: x[0], reverse=True)
            similar_pairs[i] = similarities[:20]

    return compound_data, similar_pairs


# =============================================================================
# Formula Groups (for safe name distractors)
# =============================================================================

def build_formula_groups(compound_data: list) -> dict:
    """
    Build mapping: formula -> list of compound indices with that formula.

    Used to exclude compounds sharing the same formula when generating
    name distractors (since they could all be correct answers).
    """
    formula_groups = {}
    for i, (idx, name, formula, smiles, parsed, name_source) in enumerate(compound_data):
        if formula not in formula_groups:
            formula_groups[formula] = []
        formula_groups[formula].append(i)
    return formula_groups


# =============================================================================
# Distractor Generation (Optimized with pre-computed index)
# =============================================================================

def get_distractors_from_index(compound_idx: int, compound_data: list,
                               similar_pairs: dict, target_value: str,
                               value_type: str = "formula",
                               n_distractors: int = 3) -> list:
    """
    Get distractor compounds using pre-computed similarity index.
    Fetches more candidates, filters duplicates, then selects required number.

    Args:
        compound_idx: Index of the target compound
        compound_data: List of (idx, name, formula, smiles, parsed, name_source)
        similar_pairs: Pre-computed similarity index
        target_value: The correct answer value (to filter out duplicates)
        value_type: "formula", "smiles", or "name" - which field to extract
        n_distractors: Number of distractors needed (default 3 for 4-choice MCQA)

    Returns: list of distractor values (strings)
    """
    # Map value_type to compound_data index
    value_idx = {"name": 1, "formula": 2, "smiles": 3}[value_type]

    # Collect candidates: more than needed for filtering
    candidates = []
    seen_values = {target_value}  # Start with target to exclude duplicates

    # 1. Get similar compounds (up to 10)
    similar_list = similar_pairs.get(compound_idx, [])
    for sim, other_idx in similar_list[:10]:
        value = compound_data[other_idx][value_idx]
        if value and value not in seen_values:
            candidates.append(value)
            seen_values.add(value)

    # 2. Get random compounds if not enough (up to 10 more)
    if len(candidates) < n_distractors:
        # Use random.sample instead of shuffling entire list for efficiency
        sample_size = min(100, len(compound_data))
        sample_indices = random.sample(range(len(compound_data)), sample_size)

        for other_idx in sample_indices:
            if other_idx == compound_idx:
                continue
            value = compound_data[other_idx][value_idx]
            if value and value not in seen_values:
                candidates.append(value)
                seen_values.add(value)
            if len(candidates) >= n_distractors + 5:  # Get extras for safety
                break

    # 3. Select distractors: prefer similar ones first, then random
    if len(candidates) >= n_distractors:
        # Take first n_distractors (similar ones come first)
        return candidates[:n_distractors]
    else:
        # Not enough unique candidates
        return candidates


def get_name_distractors_safe(compound_idx: int, compound_data: list,
                              similar_pairs: dict, formula_groups: dict,
                              target_name: str, target_formula: str,
                              n_distractors: int = 3) -> list:
    """
    Get name distractors, excluding compounds with same formula.

    This prevents selecting a "distractor" that is actually a correct answer
    (i.e., another compound with the same formula).

    Args:
        compound_idx: Index of the target compound
        compound_data: List of (idx, name, formula, smiles, parsed, name_source)
        similar_pairs: Pre-computed similarity index
        formula_groups: Mapping of formula -> list of compound indices
        target_name: The correct answer name
        target_formula: Formula of the target compound
        n_distractors: Number of distractors needed

    Returns: list of distractor name values (strings)
    """
    # Get indices of compounds sharing same formula (these are all "correct")
    excluded_indices = set(formula_groups.get(target_formula, []))

    # Collect candidates
    candidates = []
    seen_names = {target_name}

    # 1. Get similar compounds (excluding same-formula ones)
    similar_list = similar_pairs.get(compound_idx, [])
    for sim, other_idx in similar_list[:15]:
        if other_idx in excluded_indices:
            continue
        name = compound_data[other_idx][1]  # name is at index 1
        if name and name not in seen_names:
            candidates.append(name)
            seen_names.add(name)
        if len(candidates) >= n_distractors:
            break

    # 2. Get random compounds if not enough
    if len(candidates) < n_distractors:
        sample_size = min(200, len(compound_data))
        sample_indices = random.sample(range(len(compound_data)), sample_size)

        for other_idx in sample_indices:
            if other_idx == compound_idx or other_idx in excluded_indices:
                continue
            name = compound_data[other_idx][1]
            if name and name not in seen_names:
                candidates.append(name)
                seen_names.add(name)
            if len(candidates) >= n_distractors + 5:
                break

    return candidates[:n_distractors] if len(candidates) >= n_distractors else candidates


# =============================================================================
# Compound-Pathway Index Building
# =============================================================================

def build_compound_pathway_index(df_compounds: pd.DataFrame,
                                  df_pathways: pd.DataFrame) -> tuple:
    """
    Build bidirectional compound-pathway mapping.

    Links via:
    - compounds.kegg_pathway_id (list) -> pathways.kegg_map_id
    - compounds.smpdb_id -> pathways.smpdb_id
    - pathways.kegg_id (array) -> compounds.kegg_id
    - pathways.hmdb_id (array) -> compounds.hmdb_id

    Returns:
        - compound_to_pathways: dict[compound_df_idx] -> list of (pathway_df_idx, pathway_name)
        - pathway_to_compounds: dict[pathway_df_idx] -> list of (compound_df_idx, compound_name)
    """
    compound_to_pathways = {}
    pathway_to_compounds = {}

    # Build lookup tables for pathways
    pathway_by_kegg_map = {}  # kegg_map_id -> (pathway_idx, name)
    pathway_by_smpdb = {}     # smpdb_id -> (pathway_idx, name)

    for idx, row in df_pathways.iterrows():
        name = get_text_content(row.get('name', ''))
        if not name:
            continue

        # kegg_map_id
        kegg_map = get_text_content(row.get('kegg_map_id', ''))
        if kegg_map:
            pathway_by_kegg_map[kegg_map] = (idx, name)

        # smpdb_id
        smpdb = get_text_content(row.get('smpdb_id', ''))
        if smpdb:
            pathway_by_smpdb[smpdb] = (idx, name)

    # Build compound -> pathway links
    for comp_idx, row in df_compounds.iterrows():
        comp_name = get_primary_name(row)
        if not comp_name:
            continue

        pathways_for_compound = []

        # Link via kegg_pathway_id -> kegg_map_id
        kegg_pathway_ids = flatten_ids(row.get('kegg_pathway_id', None))
        for kp_id in kegg_pathway_ids:
            if kp_id in pathway_by_kegg_map:
                pathways_for_compound.append(pathway_by_kegg_map[kp_id])

        # Link via smpdb_id
        smpdb_ids = flatten_ids(row.get('smpdb_id', None))
        for smpdb_id in smpdb_ids:
            if smpdb_id in pathway_by_smpdb:
                pathways_for_compound.append(pathway_by_smpdb[smpdb_id])

        # Deduplicate by pathway idx
        seen_pathway_idx = set()
        unique_pathways = []
        for pw_idx, pw_name in pathways_for_compound:
            if pw_idx not in seen_pathway_idx:
                seen_pathway_idx.add(pw_idx)
                unique_pathways.append((pw_idx, pw_name))

        if unique_pathways:
            compound_to_pathways[comp_idx] = unique_pathways

    # Build pathway -> compound links from pathways.kegg_id and pathways.hmdb_id
    # Build compound lookup tables first
    compound_by_kegg = {}  # kegg_id -> (compound_idx, name)
    compound_by_hmdb = {}  # hmdb_id -> (compound_idx, name)

    for comp_idx, row in df_compounds.iterrows():
        comp_name = get_primary_name(row)
        if not comp_name:
            continue

        kegg_ids = flatten_ids(row.get('kegg_id', None))
        for kid in kegg_ids:
            compound_by_kegg[kid] = (comp_idx, comp_name)

        hmdb_ids = flatten_ids(row.get('hmdb_id', None))
        for hid in hmdb_ids:
            compound_by_hmdb[hid] = (comp_idx, comp_name)

    # Now link pathways to compounds
    for pw_idx, row in df_pathways.iterrows():
        pw_name = get_text_content(row.get('name', ''))
        if not pw_name:
            continue

        compounds_for_pathway = []

        # Link via kegg_id array in pathway
        kegg_ids = flatten_ids(row.get('kegg_id', None))
        for kid in kegg_ids:
            if kid in compound_by_kegg:
                compounds_for_pathway.append(compound_by_kegg[kid])

        # Link via hmdb_id array in pathway
        hmdb_ids = flatten_ids(row.get('hmdb_id', None))
        for hid in hmdb_ids:
            if hid in compound_by_hmdb:
                compounds_for_pathway.append(compound_by_hmdb[hid])

        # Deduplicate by compound idx
        seen_comp_idx = set()
        unique_compounds = []
        for c_idx, c_name in compounds_for_pathway:
            if c_idx not in seen_comp_idx:
                seen_comp_idx.add(c_idx)
                unique_compounds.append((c_idx, c_name))

        if unique_compounds:
            pathway_to_compounds[pw_idx] = unique_compounds

    return compound_to_pathways, pathway_to_compounds


# =============================================================================
# Compound Frequency Analysis (for filtering)
# =============================================================================

def build_compound_frequency_index(pathway_to_compounds: dict) -> dict:
    """
    Calculate pathway counts for each compound.

    Used to filter compounds appearing in too many pathways (>MAX_PATHWAYS),
    similar to MAX_REACTIONS=20 filtering in 1-4_create_relation_data.py.

    Args:
        pathway_to_compounds: dict[pathway_idx] -> list of (compound_idx, compound_name)

    Returns:
        dict[compound_name] -> pathway_count (absolute count)
    """
    compound_counts = {}

    for pw_idx, compounds in pathway_to_compounds.items():
        for comp_idx, comp_name in compounds:
            compound_counts[comp_name] = compound_counts.get(comp_name, 0) + 1

    return compound_counts


def get_valid_compounds_for_pathway(compounds: list,
                                     compound_counts: dict,
                                     max_pathways: int = MAX_PATHWAYS) -> list:
    """
    Filter out compounds appearing in too many pathways.

    Uses absolute count threshold (similar to MAX_REACTIONS=20 in 1-4).
    Compounds appearing in >max_pathways are considered too general.

    Args:
        compounds: List of (compound_idx, compound_name) tuples
        compound_counts: dict[compound_name] -> pathway_count
        max_pathways: Filter compounds appearing in >X pathways (default 20)

    Returns:
        Filtered list of (compound_idx, compound_name) tuples
    """
    valid = []
    for comp_idx, comp_name in compounds:
        count = compound_counts.get(comp_name, 0)
        if count > max_pathways:
            continue
        valid.append((comp_idx, comp_name))

    return valid


# =============================================================================
# Task Generators
# =============================================================================

def generate_formula_tasks(compound_data: list, similar_pairs: dict,
                           indices: list, task_type: str = "mcqa") -> list:
    """
    Generate name → formula tasks for given compound indices.

    Args:
        compound_data: List of (idx, name, formula, smiles, parsed, name_source)
        similar_pairs: Pre-computed similarity index
        indices: List of compound_data indices to use
        task_type: "mcqa" or "short"

    Returns:
        List of samples
    """
    samples = []

    for i in tqdm(indices, desc=f"name→formula ({task_type})"):
        orig_idx, name, formula, smiles, parsed, name_source = compound_data[i]

        if task_type == "mcqa":
            distractors = get_distractors_from_index(
                i, compound_data, similar_pairs,
                target_value=formula, value_type="formula", n_distractors=3
            )
            if len(distractors) >= 3:
                options = [formula] + distractors[:3]
                input_text, correct_label = format_mcqa_options(options, correct_idx=0)
                if input_text is not None:
                    template = random.choice(FORMULA_MCQA_TEMPLATES)
                    instruction = template.format(name=name)
                    samples.append(create_sample(
                        instruction, correct_label, "formula_mcqa", "mcqa", input_text,
                        name_source=name_source
                    ))
        else:  # short
            template = random.choice(FORMULA_SHORT_TEMPLATES)
            instruction = template.format(name=name)
            samples.append(create_sample(
                instruction, formula, "formula_short", "short_answer",
                name_source=name_source
            ))

    return samples


def generate_name_tasks(compound_data: list, similar_pairs: dict,
                        formula_groups: dict, indices: list) -> list:
    """
    Generate formula → name MCQA tasks for given compound indices.

    Uses safe distractor selection that excludes compounds with same formula.

    Args:
        compound_data: List of (idx, name, formula, smiles, parsed, name_source)
        similar_pairs: Pre-computed similarity index
        formula_groups: Mapping of formula -> list of compound indices
        indices: List of compound_data indices to use

    Returns:
        List of samples
    """
    samples = []

    for i in tqdm(indices, desc="formula→name (mcqa)"):
        orig_idx, name, formula, smiles, parsed, name_source = compound_data[i]

        # Use safe distractor selection
        distractors = get_name_distractors_safe(
            i, compound_data, similar_pairs, formula_groups,
            target_name=name, target_formula=formula, n_distractors=3
        )
        if len(distractors) >= 3:
            options = [name] + distractors[:3]
            input_text, correct_label = format_mcqa_options(options, correct_idx=0)
            if input_text is not None:
                template = random.choice(NAME_MCQA_TEMPLATES)
                instruction = template.format(formula=formula)
                samples.append(create_sample(
                    instruction, correct_label, "name_mcqa", "mcqa", input_text,
                    name_source=name_source
                ))

    return samples


# =============================================================================
# Main Generation Function
# =============================================================================

def generate_knowledge_eval_data(df_compounds: pd.DataFrame,
                                  df_pathways: pd.DataFrame,
                                  output_dir: Path,
                                  samples_per_task: int = 200,
                                  seed: int = 42):
    """
    Generate evaluation-ready knowledge tasks with train/test splits.

    Task Groups:
    - Group 1 (Formula): name→formula (Short, MCQA), formula→name (MCQA)
    - Group 2 (Pathway): metabolite→pathway (MCQA), pathway→metabolite (MCQA)

    Output structure:
    - output_dir/train/
        - name_to_formula_short.jsonl (200)
        - name_to_formula_mcqa.jsonl (200)
        - formula_to_name_mcqa.jsonl (200)
        - metabolite_to_pathway_mcqa.jsonl (200)
        - pathway_to_metabolite_mcqa.jsonl (200)
    - output_dir/test/
        - (same structure, 200 each)

    Args:
        df_compounds: Compounds DataFrame
        df_pathways: Pathways DataFrame
        output_dir: Base output directory
        samples_per_task: Number of samples per task per split (default 200)
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    np.random.seed(seed)

    train_dir = output_dir / "train"
    test_dir = output_dir / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("KNOWLEDGE EVALUATION DATA GENERATION")
    print("=" * 60)

    # =========================================================================
    # Build indices
    # =========================================================================
    print("\n[1/5] Building similarity index...")
    compound_data, similar_pairs = build_similarity_index(df_compounds)
    formula_groups = build_formula_groups(compound_data)
    print(f"  - Compounds with name+formula: {len(compound_data)}")
    print(f"  - Unique formulas: {len(formula_groups)}")

    print("\n[2/5] Building compound-pathway index...")
    compound_to_pathways, pathway_to_compounds = build_compound_pathway_index(
        df_compounds, df_pathways
    )
    print(f"  - Compounds with pathways: {len(compound_to_pathways)}")
    print(f"  - Pathways with compounds: {len(pathway_to_compounds)}")

    # Build compound counts for filtering (>MAX_PATHWAYS = too general)
    compound_counts = build_compound_frequency_index(pathway_to_compounds)
    high_freq_compounds = [(name, cnt) for name, cnt in compound_counts.items() if cnt > MAX_PATHWAYS]
    high_freq_compounds.sort(key=lambda x: x[1], reverse=True)
    print(f"  - High-frequency compounds (>{MAX_PATHWAYS} pathways): {len(high_freq_compounds)}")

    # =========================================================================
    # Group 1: Formula-related tasks
    # Need: 3 tasks × samples_per_task × 2 splits = 6 × samples_per_task compounds
    # But tasks can share compounds within same split, so need:
    # - Train compounds: samples_per_task × 3 (worst case, but can overlap)
    # - Test compounds: samples_per_task × 3 (worst case, but can overlap)
    # To be safe, sample separately for train and test with no overlap
    # =========================================================================
    print("\n[3/5] Generating Formula tasks (Group 1)...")

    # Sample compound indices for train and test (non-overlapping)
    all_compound_indices = list(range(len(compound_data)))
    random.shuffle(all_compound_indices)

    # For train: use first half, for test: use second half
    # Each task will sample from its respective pool
    midpoint = len(all_compound_indices) // 2
    train_formula_pool = all_compound_indices[:midpoint]
    test_formula_pool = all_compound_indices[midpoint:]

    # Calculate lipid statistics before filtering
    train_lipid_count = sum(1 for i in train_formula_pool
                            if is_lipid_compound(compound_data[i][1]))
    test_lipid_count = sum(1 for i in test_formula_pool
                           if is_lipid_compound(compound_data[i][1]))
    print(f"  - Train pool: {len(train_formula_pool)} "
          f"(lipid: {train_lipid_count}, {100*train_lipid_count/len(train_formula_pool):.1f}%)")
    print(f"  - Test pool: {len(test_formula_pool)} "
          f"(lipid: {test_lipid_count}, {100*test_lipid_count/len(test_formula_pool):.1f}%)")

    # Sample indices for each task with lipid ratio limiting (50% max)
    # Helper to check if compound index is lipid
    def is_lipid_idx(idx):
        return is_lipid_compound(compound_data[idx][1])

    # Apply lipid ratio filtering to each task's sample pool
    train_name_formula_short_idx = split_by_lipid_ratio(
        train_formula_pool, is_lipid_idx, samples_per_task, max_lipid_ratio=0.5
    )
    train_name_formula_mcqa_idx = split_by_lipid_ratio(
        train_formula_pool, is_lipid_idx, samples_per_task, max_lipid_ratio=0.5
    )
    train_formula_name_mcqa_idx = split_by_lipid_ratio(
        train_formula_pool, is_lipid_idx, samples_per_task, max_lipid_ratio=0.5
    )

    # Test samples (from different pool - no compound overlap with train)
    test_name_formula_short_idx = split_by_lipid_ratio(
        test_formula_pool, is_lipid_idx, samples_per_task, max_lipid_ratio=0.5
    )
    test_name_formula_mcqa_idx = split_by_lipid_ratio(
        test_formula_pool, is_lipid_idx, samples_per_task, max_lipid_ratio=0.5
    )
    test_formula_name_mcqa_idx = split_by_lipid_ratio(
        test_formula_pool, is_lipid_idx, samples_per_task, max_lipid_ratio=0.5
    )

    # Report lipid ratios after filtering
    def report_lipid_ratio(indices, name):
        lipid = sum(1 for i in indices if is_lipid_idx(i))
        print(f"    {name}: {len(indices)} samples, lipid={lipid} ({100*lipid/len(indices):.1f}%)")

    print("  Lipid ratios after filtering:")
    report_lipid_ratio(train_name_formula_short_idx, "train_short")
    report_lipid_ratio(train_name_formula_mcqa_idx, "train_mcqa")
    report_lipid_ratio(train_formula_name_mcqa_idx, "train_name")
    report_lipid_ratio(test_name_formula_short_idx, "test_short")
    report_lipid_ratio(test_name_formula_mcqa_idx, "test_mcqa")
    report_lipid_ratio(test_formula_name_mcqa_idx, "test_name")

    # Generate samples
    train_name_formula_short = generate_formula_tasks(
        compound_data, similar_pairs, train_name_formula_short_idx, "short"
    )
    train_name_formula_mcqa = generate_formula_tasks(
        compound_data, similar_pairs, train_name_formula_mcqa_idx, "mcqa"
    )
    train_formula_name_mcqa = generate_name_tasks(
        compound_data, similar_pairs, formula_groups, train_formula_name_mcqa_idx
    )

    test_name_formula_short = generate_formula_tasks(
        compound_data, similar_pairs, test_name_formula_short_idx, "short"
    )
    test_name_formula_mcqa = generate_formula_tasks(
        compound_data, similar_pairs, test_name_formula_mcqa_idx, "mcqa"
    )
    test_formula_name_mcqa = generate_name_tasks(
        compound_data, similar_pairs, formula_groups, test_formula_name_mcqa_idx
    )

    # Save
    save_samples(train_name_formula_short, train_dir / "name_to_formula_short.jsonl")
    save_samples(train_name_formula_mcqa, train_dir / "name_to_formula_mcqa.jsonl")
    save_samples(train_formula_name_mcqa, train_dir / "formula_to_name_mcqa.jsonl")

    save_samples(test_name_formula_short, test_dir / "name_to_formula_short.jsonl")
    save_samples(test_name_formula_mcqa, test_dir / "name_to_formula_mcqa.jsonl")
    save_samples(test_formula_name_mcqa, test_dir / "formula_to_name_mcqa.jsonl")

    print(f"  - Train: short={len(train_name_formula_short)}, "
          f"mcqa={len(train_name_formula_mcqa)}, "
          f"name={len(train_formula_name_mcqa)}")
    print(f"  - Test: short={len(test_name_formula_short)}, "
          f"mcqa={len(test_name_formula_mcqa)}, "
          f"name={len(test_formula_name_mcqa)}")

    # =========================================================================
    # Group 2: Pathway-related tasks
    # =========================================================================
    print("\n[4/5] Generating Pathway tasks (Group 2)...")

    # For metabolite→pathway: sample from compounds with pathway links
    # For pathway→metabolite: sample from pathways with compound links
    # These two tasks use different entity types, so splitting is different

    # Split compounds with pathways into train/test
    compounds_with_pathways = list(compound_to_pathways.keys())
    random.shuffle(compounds_with_pathways)
    mid_comp = len(compounds_with_pathways) // 2
    train_met_path_pool_raw = compounds_with_pathways[:mid_comp]
    test_met_path_pool_raw = compounds_with_pathways[mid_comp:]

    # Apply lipid ratio filtering to metabolite→pathway pools
    # Helper to check if compound index is lipid
    def is_lipid_compound_idx(comp_idx):
        comp_name = get_primary_name(df_compounds.loc[comp_idx])
        return is_lipid_compound(comp_name)

    train_met_path_pool = split_by_lipid_ratio(
        train_met_path_pool_raw, is_lipid_compound_idx,
        samples_per_task * 2, max_lipid_ratio=0.5  # Request 2x for filtering margin
    )
    test_met_path_pool = split_by_lipid_ratio(
        test_met_path_pool_raw, is_lipid_compound_idx,
        samples_per_task * 2, max_lipid_ratio=0.5
    )

    # Split pathways with compounds into train/test
    pathways_with_compounds = list(pathway_to_compounds.keys())
    random.shuffle(pathways_with_compounds)
    mid_path = len(pathways_with_compounds) // 2
    train_path_met_pool_raw = pathways_with_compounds[:mid_path]
    test_path_met_pool_raw = pathways_with_compounds[mid_path:]

    # Apply lipid ratio filtering to pathway→metabolite pools
    def is_lipid_pathway_idx(pw_idx):
        pw_name = get_text_content(df_pathways.loc[pw_idx].get('name', ''))
        return is_lipid_pathway(pw_name)

    train_path_met_pool = split_by_lipid_ratio(
        train_path_met_pool_raw, is_lipid_pathway_idx,
        samples_per_task * 5, max_lipid_ratio=0.5
    )
    test_path_met_pool = split_by_lipid_ratio(
        test_path_met_pool_raw, is_lipid_pathway_idx,
        samples_per_task * 5, max_lipid_ratio=0.5
    )

    # Report lipid ratios
    def count_lipid_compounds(pool):
        return sum(1 for idx in pool if is_lipid_compound_idx(idx))

    def count_lipid_pathways(pool):
        return sum(1 for idx in pool if is_lipid_pathway_idx(idx))

    train_met_lipid = count_lipid_compounds(train_met_path_pool)
    test_met_lipid = count_lipid_compounds(test_met_path_pool)
    train_pw_lipid = count_lipid_pathways(train_path_met_pool)
    test_pw_lipid = count_lipid_pathways(test_path_met_pool)

    print(f"  - metabolite→pathway: train pool={len(train_met_path_pool)} "
          f"(lipid: {train_met_lipid}, {100*train_met_lipid/len(train_met_path_pool):.1f}%), "
          f"test pool={len(test_met_path_pool)} "
          f"(lipid: {test_met_lipid}, {100*test_met_lipid/len(test_met_path_pool):.1f}%)")
    print(f"  - pathway→metabolite: train pool={len(train_path_met_pool)} "
          f"(lipid: {train_pw_lipid}, {100*train_pw_lipid/len(train_path_met_pool):.1f}%), "
          f"test pool={len(test_path_met_pool)} "
          f"(lipid: {test_pw_lipid}, {100*test_pw_lipid/len(test_path_met_pool):.1f}%)")

    # Generate metabolite → pathway samples (with trivial match filtering)
    train_met_pathway, train_met_stats = generate_metabolite_pathway_from_pool(
        df_compounds, compound_to_pathways, df_pathways,
        train_met_path_pool, samples_per_task
    )
    test_met_pathway, test_met_stats = generate_metabolite_pathway_from_pool(
        df_compounds, compound_to_pathways, df_pathways,
        test_met_path_pool, samples_per_task
    )

    # Generate pathway → metabolite samples (with count-based filtering + pathway-disjoint distractors)
    train_pathway_met, train_pw_stats = generate_pathway_metabolite_from_pool(
        df_pathways, pathway_to_compounds, df_compounds,
        train_path_met_pool, samples_per_task, compound_counts, compound_to_pathways
    )
    test_pathway_met, test_pw_stats = generate_pathway_metabolite_from_pool(
        df_pathways, pathway_to_compounds, df_compounds,
        test_path_met_pool, samples_per_task, compound_counts, compound_to_pathways
    )

    # Aggregate filtering statistics
    total_trivial_filtered = (train_met_stats["trivial_filtered_count"] +
                               test_met_stats["trivial_filtered_count"])
    all_trivial_pairs = (train_met_stats["trivial_filtered_pairs"] +
                          test_met_stats["trivial_filtered_pairs"])

    # Merge high-frequency compound statistics
    all_high_freq_filtered = {}
    for stats in [train_pw_stats, test_pw_stats]:
        for comp_name, count in stats["high_freq_filtered"].items():
            all_high_freq_filtered[comp_name] = all_high_freq_filtered.get(comp_name, 0) + count

    total_pathways_skipped = (train_pw_stats["pathways_skipped_all_filtered"] +
                               test_pw_stats["pathways_skipped_all_filtered"])

    print(f"  - Trivial pathway matches filtered: {total_trivial_filtered}")
    print(f"  - High-frequency compounds filtered: {len(all_high_freq_filtered)} unique")
    print(f"  - Pathways skipped (all filtered): {total_pathways_skipped}")

    # Save
    save_samples(train_met_pathway, train_dir / "metabolite_to_pathway_mcqa.jsonl")
    save_samples(test_met_pathway, test_dir / "metabolite_to_pathway_mcqa.jsonl")
    save_samples(train_pathway_met, train_dir / "pathway_to_metabolite_mcqa.jsonl")
    save_samples(test_pathway_met, test_dir / "pathway_to_metabolite_mcqa.jsonl")

    print(f"  - metabolite→pathway: train={len(train_met_pathway)}, test={len(test_met_pathway)}")
    print(f"  - pathway→metabolite: train={len(train_pathway_met)}, test={len(test_pathway_met)}")

    # =========================================================================
    # Summary
    # =========================================================================
    print("\n[5/5] Generating summary...")

    train_total = (len(train_name_formula_short) + len(train_name_formula_mcqa) +
                   len(train_formula_name_mcqa) + len(train_met_pathway) +
                   len(train_pathway_met))
    test_total = (len(test_name_formula_short) + len(test_name_formula_mcqa) +
                  len(test_formula_name_mcqa) + len(test_met_pathway) +
                  len(test_pathway_met))

    # Prepare filtered compound list for summary (sorted by pathway count descending)
    filtered_compounds = [(name, compound_counts.get(name, 0))
                          for name in all_high_freq_filtered.keys()]
    filtered_compounds.sort(key=lambda x: x[1], reverse=True)

    summary_lines = [
        "=" * 70,
        "KNOWLEDGE EVALUATION DATA SUMMARY",
        "=" * 70,
        f"Output Directory: {output_dir}",
        f"Samples per task: {samples_per_task}",
        f"Random seed: {seed}",
        f"MAX_PATHWAYS threshold: {MAX_PATHWAYS}",
        "",
        "TRAIN:",
        f"  name_to_formula_short.jsonl:      {len(train_name_formula_short):>6}",
        f"  name_to_formula_mcqa.jsonl:       {len(train_name_formula_mcqa):>6}",
        f"  formula_to_name_mcqa.jsonl:       {len(train_formula_name_mcqa):>6}",
        f"  metabolite_to_pathway_mcqa.jsonl: {len(train_met_pathway):>6}",
        f"  pathway_to_metabolite_mcqa.jsonl: {len(train_pathway_met):>6}",
        f"  TOTAL:                            {train_total:>6}",
        "",
        "TEST:",
        f"  name_to_formula_short.jsonl:      {len(test_name_formula_short):>6}",
        f"  name_to_formula_mcqa.jsonl:       {len(test_name_formula_mcqa):>6}",
        f"  formula_to_name_mcqa.jsonl:       {len(test_formula_name_mcqa):>6}",
        f"  metabolite_to_pathway_mcqa.jsonl: {len(test_met_pathway):>6}",
        f"  pathway_to_metabolite_mcqa.jsonl: {len(test_pathway_met):>6}",
        f"  TOTAL:                            {test_total:>6}",
        "",
        f"GRAND TOTAL: {train_total + test_total}",
        "",
        "=" * 70,
        "FILTERED METABOLITES (pathway_to_metabolite task)",
        "=" * 70,
        "",
        f"Rationale: Metabolites appearing in >{MAX_PATHWAYS} pathways are too general",
        "and don't test pathway-specific knowledge (similar to 1-4's MAX_REACTIONS=20).",
        "",
        f"High-Frequency Compounds (>{MAX_PATHWAYS} pathways):",
    ]

    # Add filtered compounds with their pathway counts
    for name, pathway_count in filtered_compounds[:30]:  # Limit to 30 for readability
        filter_count = all_high_freq_filtered.get(name, 0)
        summary_lines.append(f"  - {name} ({pathway_count} pathways, filtered {filter_count} times)")
    if len(filtered_compounds) > 30:
        summary_lines.append(f"  ... and {len(filtered_compounds) - 30} more")

    summary_lines.extend([
        "",
        f"Total unique compounds filtered: {len(all_high_freq_filtered)}",
        f"Pathways skipped (all compounds filtered): {total_pathways_skipped}",
        "",
        "=" * 70,
        "FILTERED PAIRS (metabolite_to_pathway task)",
        "=" * 70,
        "",
        "Rationale: Excluded compound-pathway pairs where compound name appears",
        "as substring in pathway name (trivial string matching).",
        "",
        "Examples of filtered trivial matches:",
    ])

    # Add example trivial pairs
    for comp_name, pw_name in all_trivial_pairs[:20]:
        summary_lines.append(f"  - \"{comp_name}\" in \"{pw_name}\"")
    if len(all_trivial_pairs) > 20:
        summary_lines.append(f"  ... and more")

    summary_lines.extend([
        "",
        f"Total trivial pairs filtered: {total_trivial_filtered}",
        "",
        "=" * 70,
    ])

    summary_text = "\n".join(summary_lines)
    print(summary_text)

    with open(output_dir / "summary.txt", "w") as f:
        f.write(summary_text)

    print(f"\nDone! Output saved to {output_dir}")


def generate_metabolite_pathway_from_pool(df_compounds: pd.DataFrame,
                                           compound_to_pathways: dict,
                                           df_pathways: pd.DataFrame,
                                           pool: list,
                                           n_samples: int) -> tuple:
    """
    Generate metabolite→pathway MCQA from a specific compound pool.

    Filters out trivial pairs where compound name appears in pathway name,
    as these can be solved by simple string matching rather than metabolic knowledge.

    Args:
        df_compounds: Compounds DataFrame
        compound_to_pathways: Mapping of compound_idx -> list of (pathway_idx, pathway_name)
        df_pathways: Pathways DataFrame
        pool: List of compound indices to sample from
        n_samples: Number of samples to generate

    Returns:
        Tuple of (samples, stats) where stats contains filtering statistics
    """
    samples = []
    trivial_filtered_count = 0
    trivial_filtered_pairs = []  # For logging

    # Get all pathway names for distractor pool
    all_pathways = []
    for pw_idx, row in df_pathways.iterrows():
        pw_name = get_text_content(row.get('name', ''))
        if pw_name:
            all_pathways.append((pw_idx, pw_name))

    # Shuffle pool and iterate until we have enough samples
    shuffled_pool = pool.copy()
    random.shuffle(shuffled_pool)

    with tqdm(total=n_samples, desc="metabolite→pathway") as pbar:
        for comp_idx in shuffled_pool:
            if len(samples) >= n_samples:
                break

            if comp_idx not in compound_to_pathways:
                continue

            pathways = compound_to_pathways[comp_idx]
            if not pathways:
                continue

            # Get compound name
            row = df_compounds.loc[comp_idx]
            comp_name = get_primary_name(row)
            if not comp_name:
                continue

            # Filter out trivial pathway matches (compound name in pathway name)
            non_trivial_pathways = []
            for pw_idx, pw_name in pathways:
                if is_trivial_pathway_match(comp_name, pw_name):
                    trivial_filtered_count += 1
                    if len(trivial_filtered_pairs) < 100:  # Limit logging
                        trivial_filtered_pairs.append((comp_name, pw_name))
                else:
                    non_trivial_pathways.append((pw_idx, pw_name))

            if not non_trivial_pathways:
                continue  # All pathways for this compound are trivial

            # Pick one non-trivial pathway as correct answer
            pw_idx, correct_pathway = random.choice(non_trivial_pathways)

            # Get distractors (exclude all pathways linked to this compound)
            correct_pw_indices = {pw[0] for pw in pathways}
            distractor_pool = [(idx, name) for idx, name in all_pathways
                              if idx not in correct_pw_indices and name != correct_pathway]

            if len(distractor_pool) < 3:
                continue

            # KNW-1 fix: stratified distractor sampling (same-type ≥1, diff-type ≥1)
            correct_is_lipid = is_lipid_pathway(correct_pathway)
            lipid_dist = [(idx, name) for idx, name in distractor_pool if is_lipid_pathway(name)]
            non_lipid_dist = [(idx, name) for idx, name in distractor_pool if not is_lipid_pathway(name)]

            if correct_is_lipid:
                same_pool, diff_pool = lipid_dist, non_lipid_dist
            else:
                same_pool, diff_pool = non_lipid_dist, lipid_dist

            if len(same_pool) >= 1 and len(diff_pool) >= 1:
                d_same = random.sample(same_pool, 1)
                d_diff = random.sample(diff_pool, 1)
                remaining = [d for d in distractor_pool if d not in d_same and d not in d_diff]
                d_rest = random.sample(remaining, 1) if remaining else []
                distractors = d_same + d_diff + d_rest
            else:
                distractors = random.sample(distractor_pool, 3)

            distractor_names = [d[1] for d in distractors]

            options = [correct_pathway] + distractor_names
            input_text, correct_label = format_mcqa_options(options, correct_idx=0)

            if input_text is not None:
                template = random.choice(METABOLITE_PATHWAY_MCQA_TEMPLATES)
                instruction = template.format(name=comp_name)
                samples.append(create_sample(
                    instruction, correct_label, "metabolite_pathway_mcqa", "mcqa", input_text
                ))
                pbar.update(1)

    stats = {
        "trivial_filtered_count": trivial_filtered_count,
        "trivial_filtered_pairs": trivial_filtered_pairs,
    }

    return samples, stats


def generate_pathway_metabolite_from_pool(df_pathways: pd.DataFrame,
                                           pathway_to_compounds: dict,
                                           df_compounds: pd.DataFrame,
                                           pool: list,
                                           n_samples: int,
                                           compound_counts: dict,
                                           compound_to_pathways: dict) -> tuple:
    """
    Generate pathway→metabolite MCQA from a specific pathway pool.

    Filters compounds appearing in >MAX_PATHWAYS pathways (too general).
    Distractors must be pathway-disjoint (not share ANY pathway with correct answer).

    Args:
        df_pathways: Pathways DataFrame
        pathway_to_compounds: Mapping of pathway_idx -> list of (compound_idx, compound_name)
        df_compounds: Compounds DataFrame
        pool: List of pathway indices to sample from
        n_samples: Number of samples to generate
        compound_counts: dict[compound_name] -> pathway_count
        compound_to_pathways: Mapping of compound_idx -> list of (pathway_idx, pathway_name)

    Returns:
        Tuple of (samples, stats) where stats contains filtering statistics
    """
    samples = []
    high_freq_filtered = {}  # compound_name -> count of times filtered
    pathways_skipped_all_filtered = 0
    trivial_match_filtered = 0

    # Build compound -> pathway_set mapping for pathway-disjoint distractor validation
    compound_pathway_sets = {}  # comp_idx -> set of pathway indices
    for comp_idx in compound_to_pathways:
        pathway_indices = {pw[0] for pw in compound_to_pathways[comp_idx]}
        compound_pathway_sets[comp_idx] = pathway_indices

    # Get all compound names for distractor pool (filter high-frequency only)
    all_compounds = []
    for comp_idx, row in df_compounds.iterrows():
        comp_name = get_primary_name(row)
        if comp_name:
            count = compound_counts.get(comp_name, 0)
            if count <= MAX_PATHWAYS:
                all_compounds.append((comp_idx, comp_name))

    # Shuffle pool and iterate until we have enough samples
    shuffled_pool = pool.copy()
    random.shuffle(shuffled_pool)

    with tqdm(total=n_samples, desc="pathway→metabolite") as pbar:
        for pw_idx in shuffled_pool:
            if len(samples) >= n_samples:
                break

            if pw_idx not in pathway_to_compounds:
                continue

            compounds = pathway_to_compounds[pw_idx]
            if not compounds:
                continue

            # Get pathway name
            row = df_pathways.loc[pw_idx]
            pw_name = get_text_content(row.get('name', ''))
            if not pw_name:
                continue

            # Filter out high-frequency compounds
            valid_compounds = get_valid_compounds_for_pathway(
                compounds, compound_counts, max_pathways=MAX_PATHWAYS
            )

            # Track filtered compounds for statistics
            for comp_idx, comp_name in compounds:
                if (comp_idx, comp_name) not in [(c[0], c[1]) for c in valid_compounds]:
                    high_freq_filtered[comp_name] = high_freq_filtered.get(comp_name, 0) + 1

            if not valid_compounds:
                pathways_skipped_all_filtered += 1
                continue

            # Filter trivial matches (compound name appears in pathway name)
            non_trivial_compounds = [
                (idx, name) for idx, name in valid_compounds
                if not is_trivial_pathway_match(name, pw_name)
            ]

            if not non_trivial_compounds:
                trivial_match_filtered += 1
                continue

            # Pick one non-trivial compound as correct answer
            comp_idx, correct_compound = random.choice(non_trivial_compounds)

            # Get correct compound's pathway set for disjoint validation
            correct_pathway_set = compound_pathway_sets.get(comp_idx, set())

            # Get pathway-disjoint distractors (must not share ANY pathway with correct answer)
            # Also exclude all compounds in this pathway
            correct_comp_indices = {c[0] for c in compounds}
            disjoint_pool = []
            for idx, name in all_compounds:
                if idx in correct_comp_indices or name == correct_compound:
                    continue
                other_pathways = compound_pathway_sets.get(idx, set())
                # Must be pathway-disjoint
                if other_pathways.isdisjoint(correct_pathway_set):
                    disjoint_pool.append((idx, name))

            if len(disjoint_pool) < 3:
                continue

            # Stratified distractor sampling (same-type ≥1, diff-type ≥1)
            correct_is_lipid = is_lipid_compound(correct_compound)
            lipid_dist = [(idx, name) for idx, name in disjoint_pool if is_lipid_compound(name)]
            non_lipid_dist = [(idx, name) for idx, name in disjoint_pool if not is_lipid_compound(name)]

            if correct_is_lipid:
                same_pool, diff_pool = lipid_dist, non_lipid_dist
            else:
                same_pool, diff_pool = non_lipid_dist, lipid_dist

            if len(same_pool) >= 1 and len(diff_pool) >= 1:
                d_same = random.sample(same_pool, 1)
                d_diff = random.sample(diff_pool, 1)
                remaining = [d for d in disjoint_pool if d not in d_same and d not in d_diff]
                d_rest = random.sample(remaining, 1) if remaining else []
                distractors = d_same + d_diff + d_rest
            else:
                distractors = random.sample(disjoint_pool, 3)

            distractor_names = [d[1] for d in distractors]

            options = [correct_compound] + distractor_names
            input_text, correct_label = format_mcqa_options(options, correct_idx=0)

            if input_text is not None:
                template = random.choice(PATHWAY_METABOLITE_MCQA_TEMPLATES)
                instruction = template.format(pathway_name=pw_name)
                samples.append(create_sample(
                    instruction, correct_label, "pathway_metabolite_mcqa", "mcqa", input_text
                ))
                pbar.update(1)

    stats = {
        "high_freq_filtered": high_freq_filtered,
        "pathways_skipped_all_filtered": pathways_skipped_all_filtered,
        "trivial_match_filtered": trivial_match_filtered,
    }

    return samples, stats


# =============================================================================
# Main
# =============================================================================

def main():
    """Main entry point for knowledge task data generation."""
    # Load data
    print("Loading data...")
    df_compounds = pd.read_parquet(COMPOUNDS_FILE)
    df_pathways = pd.read_parquet(PATHWAYS_FILE)
    print(f"  - Compounds: {len(df_compounds)}")
    print(f"  - Pathways: {len(df_pathways)}")

    # Generate knowledge evaluation data
    # Output to knowledge subdirectory
    output_dir = OUTPUT_DIR / "knowledge"
    generate_knowledge_eval_data(
        df_compounds, df_pathways, output_dir,
        samples_per_task=200, seed=42
    )


if __name__ == "__main__":
    main()
