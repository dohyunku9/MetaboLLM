"""
Shared utilities for instruction tuning data generation.

Functions are shared between:
- 1-1_create_knowledge_data.py (formula/pathway MCQA tasks)
- 1-2_create_understanding_data.py (description long answer tasks)
- 1-3_create_class_identification_data.py (classification MCQA tasks)
"""

import json
import random
from pathlib import Path

import numpy as np

from llm.data.instruct.system_prompt import get_system_prompt

# Re-exported so the 1-1..1-4 generation scripts import every helper they need
# from this one module.
from llm.data.shared_utils import (  # noqa: F401
    clean_text,
    get_text_content,
    word_count,
    flatten_ids,
    get_primary_name,
    get_primary_name_with_source,
    # Import cleaning helpers for clean_description_text
    clean_boilerplate,
    clean_references,
    clean_placeholders,
    strip_html_tags,
    fix_spacing,
)


# =============================================================================
# Name Cleaning (for Instruction Tuning)
# =============================================================================

def get_clean_compound_name(row) -> str:
    """Get primary compound name, extracting first name before semicolons.

    Source data (HMDB/KEGG/PubChem) stores multiple synonyms as
    semicolon-separated strings (e.g., "L-Carnitine;Levocarnitine;Carnitor").
    This returns only the primary name (first segment).

    Args:
        row: DataFrame row with hmdb_name/kegg_name/pubchem_name columns

    Returns:
        Primary compound name without synonym suffixes
    """
    name = get_primary_name(row)
    if name and ';' in name:
        name = name.split(';')[0].strip()
    return name


# =============================================================================
# Description Text Cleaning (for Instruction Tuning)
# =============================================================================

def clean_description_text(text: str, entry_type: str = "compound") -> str:
    """
    Apply all cleaning functions to a text entry for instruction tuning.
    
    Boilerplate handling (compounds only):
    - Removes all boilerplate by default when called without a tracker
    - To enable 1% preservation (min 50, max 500 samples), use BoilerplateTracker
      with two-pass processing (see shared_utils.BoilerplateTracker for usage)
    
    Args:
        text: The text to clean
        entry_type: "compound", "pathway", or "enzyme"
    
    Returns:
        Cleaned text
    """
    if not text or not isinstance(text, str):
        return text
    
    # Problem 1: Clean boilerplate (compounds only)
    if entry_type == "compound":
        text = clean_boilerplate(text)
    
    # Problem 2: Clean references (all types)
    text = clean_references(text)

    # Strip HTML tags and entities (all types)
    text = strip_html_tags(text)

    # Problem 3: Clean placeholders (all types)
    text = clean_placeholders(text)
    
    # Fix spacing issues
    text = fix_spacing(text)
    
    return text


# =============================================================================
# Lipid Compound Detection
# =============================================================================
#
# Lipid compounds dominate the metabolite dataset (67-100% depending on task).
# To ensure diverse training data, we limit lipid representation to 50%.
#
# Detection criteria:
# 1. Compound names: Prefix-based (e.g., "CL(", "TG(", "PC(")
# 2. Pathway names: Keyword-based (e.g., "Cardiolipin", "Triacylglycerol")
# =============================================================================

# Lipid compound name prefixes (shorthand lipid notation)
LIPID_PREFIXES = (
    'CL(', 'TG(', 'DG(', 'MG(', 'PC(', 'PE(', 'PG(', 'PI(', 'PS(', 'PA(',
    'SM(', 'Cer(', 'LPC(', 'LPE(', 'PGP(', 'CAR(', 'CE(',
    'PE-NMe(', 'PE-NMe2(',  # Methylated phosphatidylethanolamines
    'CDP-DG(', 'PIP(', 'PIP2(', 'PIP3(',  # CDP-diacylglycerols and phosphoinositides
)

# Lipid pathway keywords
LIPID_PATHWAY_KEYWORDS = (
    'Cardiolipin', 'Triacylglycerol', 'Phosphatidyl', 'Sphingolipid',
    'Glycerolipid', 'Diacylglycerol', 'Fatty Acid', 'Acylcarnitine',
)


def is_lipid_compound(name: str) -> bool:
    """
    Check if compound name indicates a lipid.

    Uses prefix matching for shorthand lipid notation (e.g., "CL(18:0/18:1/18:2/18:3)").

    Args:
        name: Compound name to check

    Returns:
        True if the compound is a lipid based on naming convention
    """
    if not name:
        return False
    return name.startswith(LIPID_PREFIXES)


def is_lipid_pathway(name: str) -> bool:
    """
    Check if pathway name indicates a lipid-related pathway.

    Uses keyword matching for common lipid pathway terms.

    Args:
        name: Pathway name to check

    Returns:
        True if the pathway is lipid-related based on keywords
    """
    if not name:
        return False
    name_lower = name.lower()
    return any(kw.lower() in name_lower for kw in LIPID_PATHWAY_KEYWORDS)


def split_by_lipid_ratio(samples: list, is_lipid_fn, target_count: int,
                         max_lipid_ratio: float = 0.5) -> list:
    """
    Select samples while maintaining lipid ratio limit.

    Splits samples into lipid/non-lipid groups and selects to maintain
    the target ratio. If not enough non-lipid samples exist, uses
    available non-lipid samples and fills remainder with lipid samples.

    Args:
        samples: List of samples (any type that is_lipid_fn can check)
        is_lipid_fn: Function that takes a sample and returns True if lipid
        target_count: Total number of samples to select
        max_lipid_ratio: Maximum ratio of lipid samples (default 0.5)

    Returns:
        Selected samples with lipid ratio <= max_lipid_ratio (if possible)
    """
    # Separate lipid and non-lipid samples
    lipid_samples = [s for s in samples if is_lipid_fn(s)]
    non_lipid_samples = [s for s in samples if not is_lipid_fn(s)]

    # Shuffle both pools
    random.shuffle(lipid_samples)
    random.shuffle(non_lipid_samples)

    # Calculate target counts
    max_lipid = int(target_count * max_lipid_ratio)
    target_non_lipid = target_count - max_lipid

    # Select non-lipid samples (use all available if not enough)
    selected_non_lipid = non_lipid_samples[:target_non_lipid]

    # Fill remaining slots with lipid samples
    remaining_slots = target_count - len(selected_non_lipid)
    selected_lipid = lipid_samples[:remaining_slots]

    # Backfill: if lipid pool is insufficient, fill with more non-lipid
    total_selected = len(selected_non_lipid) + len(selected_lipid)
    if total_selected < target_count:
        backfill_count = target_count - total_selected
        backfill = non_lipid_samples[len(selected_non_lipid):len(selected_non_lipid) + backfill_count]
        selected_non_lipid = selected_non_lipid + backfill

    # Combine and shuffle
    result = selected_lipid + selected_non_lipid
    random.shuffle(result)

    return result


def cap_template_samples(samples: list, classifier_fn, cap_per_class: int,
                         seed: int = None) -> list:
    """
    Cap the number of samples per template class to reduce redundancy.

    Groups samples by class (determined by classifier_fn), then randomly
    selects up to cap_per_class samples from each group. Samples with
    class=None are always kept (no cap applied).

    Args:
        samples: List of samples (any type that classifier_fn can process)
        classifier_fn: Function that takes a sample and returns a class key (str)
                       or None (no cap applied, always kept)
        cap_per_class: Maximum number of samples to keep per class
        seed: Random seed for reproducible selection (uses local Random instance)

    Returns:
        Filtered samples preserving original order
    """
    rng = random.Random(seed)

    # Group sample indices by class
    class_indices = {}  # class_key -> list of indices
    uncapped_indices = []  # indices with class=None

    for i, sample in enumerate(samples):
        cls = classifier_fn(sample)
        if cls is None:
            uncapped_indices.append(i)
        else:
            if cls not in class_indices:
                class_indices[cls] = []
            class_indices[cls].append(i)

    # Select up to cap_per_class from each class
    kept_indices = set(uncapped_indices)
    for cls, indices in class_indices.items():
        if len(indices) <= cap_per_class:
            kept_indices.update(indices)
        else:
            selected = rng.sample(indices, cap_per_class)
            kept_indices.update(selected)

    # Return in original order
    return [samples[i] for i in sorted(kept_indices)]


def is_trivial_pathway_match(compound_name: str, pathway_name: str) -> bool:
    """
    Check if compound-pathway pair is trivial (compound name appears in pathway name).

    For metabolite_to_pathway MCQA task, pairs where the compound name literally
    appears in the pathway name are trivial because they can be solved by simple
    string matching rather than metabolic knowledge.

    Examples of trivial matches:
    - "Nicotine" in "Nicotine Action Pathway"
    - "Glucose" in "Glucose Metabolism"
    - "TG(18:0/18:1/18:2)" in "De Novo Triacylglycerol Biosynthesis TG(18:0/18:1/18:2)"
    - "CL(i-14:0/...)[rac]" in "Cardiolipin Biosynthesis CL(i-14:0/...)"

    Args:
        compound_name: Name of the metabolite/compound
        pathway_name: Name of the pathway

    Returns:
        True if the compound name appears as a substring in the pathway name
    """
    import re

    if not compound_name or not pathway_name:
        return False

    # Strip stereochemistry/isomer suffixes: [rac], [S], [R], [iso], etc.
    clean_compound = re.sub(r'\[.*?\]$', '', compound_name).strip()

    # Case-insensitive substring check
    return clean_compound.lower() in pathway_name.lower()


# =============================================================================
# Sample Generation
# =============================================================================

def create_sample(instruction: str, output: str, task_name: str,
                  format_type: str, input_text: str = "", **tags) -> dict:
    """
    Create a single training sample in messages format with system prompt.

    Args:
        instruction: User instruction/question
        output: Expected response
        task_name: Task name for system prompt lookup (e.g., "formula_mcqa")
        format_type: Format type tag (e.g., "mcqa", "short_answer", "long_answer")
        input_text: Optional input (e.g., MCQA options)
        **tags: Additional tags for filtering/sampling

    Returns:
        Sample dict with messages format and metadata tags.
    """
    # Get system prompt for this task
    system_prompt = get_system_prompt(task_name)

    # Build user content: instruction + input (if exists)
    if input_text:
        user_content = f"{instruction}\n\n{input_text}"
    else:
        user_content = instruction

    # Create messages format
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": output},
    ]

    sample = {
        "messages": messages,
        "task_name": task_name,
        "format": format_type,
    }
    # Add any additional tags (e.g., desc_source, name_source, pathway_count)
    sample.update(tags)
    return sample


# =============================================================================
# MCQA Formatting
# =============================================================================

# MCQA label format - single format for evaluation consistency
MCQA_LABELS = ["A.", "B.", "C.", "D."]


def format_mcqa_options(options: list, correct_idx: int = 0) -> tuple:
    """
    Format MCQA options with A./B./C./D. labels, newline-separated.
    Returns: (formatted_input, correct_label) or (None, None) if duplicates exist
    """
    # Check for duplicates - if any, return None
    if len(options) != len(set(options)):
        return None, None

    # Shuffle options, keeping track of correct answer
    indexed = list(enumerate(options))
    random.shuffle(indexed)

    formatted = []
    correct_label = ""
    for i, (orig_idx, opt) in enumerate(indexed):
        formatted.append(f"{MCQA_LABELS[i]} {opt}")
        if orig_idx == correct_idx:
            correct_label = MCQA_LABELS[i]

    options_text = "\n".join(formatted)
    return options_text, correct_label


def save_samples(samples: list, output_path: Path):
    """Save samples to JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
