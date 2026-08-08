"""
Create understanding task data for Metabolite LLM instruction tuning.

Generates training/test data for understanding tasks:
- Metabolite description (HMDB only)
- Pathway description
- Enzyme description (NEW)

Usage:
    python src/llm/data/instruct/1-2_create_understanding_data.py
"""

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

# Import prompt templates
from llm.data.instruct.user_prompt import (
    PATHWAY_DESC_TEMPLATES,
    COMPOUND_DESC_TEMPLATES,
    ENZYME_DESC_TEMPLATES,
)
# Import shared utilities
from llm.data.instruct.utils import (
    get_text_content,
    word_count,
    get_primary_name,
    create_sample,
    save_samples,
    is_lipid_compound,
    is_lipid_pathway,
    split_by_lipid_ratio,
    cap_template_samples,
    clean_description_text,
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
ENZYMES_FILE = Path(os.getenv(
    "ENZYMES_FILE",
    str(DATA_DIR / "metabolite_db/combined_enzymes.parquet")
))
OUTPUT_DIR = Path(os.getenv(
    "INSTRUCT_DATA_DIR",
    str(DATA_DIR / "llm/instruct")
))

SENTENCE_TERMINAL_PUNCT = ('.', ')', ']', '?', '!', '"', "'")


def is_complete_text(text: str) -> bool:
    """Check if text ends with sentence-terminal punctuation."""
    stripped = text.rstrip()
    return bool(stripped) and stripped.endswith(SENTENCE_TERMINAL_PUNCT)


def deduplicate_train_test(train_data: list, test_data: list,
                           remaining_pool: list) -> tuple:
    """Remove entity overlap between train and test splits.

    If a test entity also appears in train, replace it with an unused entity
    from the remaining pool.

    Args:
        train_data: List of tuples where first element is entity_name
        test_data: List of tuples where first element is entity_name
        remaining_pool: Extra samples not yet assigned to train/test

    Returns:
        Tuple of (train_data, test_data) with no entity overlap
    """
    train_entities = {sample[0] for sample in train_data}
    clean_test = [sample for sample in test_data
                  if sample[0] not in train_entities]

    removed = len(test_data) - len(clean_test)
    if removed > 0:
        # Fill from remaining pool (excluding train entities)
        backfill = [sample for sample in remaining_pool
                    if sample[0] not in train_entities
                    and sample[0] not in {s[0] for s in clean_test}]
        clean_test.extend(backfill[:removed])
        print(f"  Entity dedup: removed {removed} test overlaps, "
              f"backfilled {min(removed, len(backfill))}")

    return train_data, clean_test


# =============================================================================
# Enzyme Name Extraction (specific to this script)
# =============================================================================

def get_enzyme_name(name_field: str) -> str:
    """Extract first enzyme name from semicolon-separated NAME field.

    Returns empty string if the name starts with 'Deleted' or 'Transferred'.
    """
    if not name_field or pd.isna(name_field):
        return ""
    first_name = name_field.split(';')[0].strip()
    if first_name.lower().startswith(('deleted', 'transferred')):
        return ""
    return first_name


# =============================================================================
# Task Generators
# =============================================================================

def generate_metabolite_descriptions(df: pd.DataFrame, n_train: int, n_test: int,
                                      seed: int) -> tuple:
    """
    Generate metabolite description samples using HMDB descriptions only.

    Applies lipid ratio filtering (50% max) to ensure diverse representation
    of metabolite classes beyond lipids.

    Args:
        df: Compound dataframe
        n_train: Number of training samples
        n_test: Number of test samples
        seed: Random seed

    Returns:
        Tuple of (train_samples, test_samples)
    """
    MIN_WORDS = 60
    valid_samples = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Metabolite Desc"):
        name = get_primary_name(row)
        if not name:
            continue

        # HMDB only - exclude PubChem
        hmdb_desc = get_text_content(row.get('hmdb_description', ''))
        hmdb_desc = clean_description_text(hmdb_desc, entry_type="compound")

        if not hmdb_desc or word_count(hmdb_desc) < MIN_WORDS:
            continue
        if not is_complete_text(hmdb_desc):
            continue

        valid_samples.append((name, hmdb_desc))

    # Description-level dedup: remove entries sharing identical response text
    seen_descs = set()
    deduped_samples = []
    for name, desc in valid_samples:
        if desc not in seen_descs:
            seen_descs.add(desc)
            deduped_samples.append((name, desc))
    desc_dupes = len(valid_samples) - len(deduped_samples)
    valid_samples = deduped_samples
    if desc_dupes > 0:
        print(f"Description dedup: removed {desc_dupes} duplicate responses")

    # Count lipids before filtering
    lipid_count = sum(1 for name, _ in valid_samples if is_lipid_compound(name))
    print(f"Valid metabolite samples: {len(valid_samples)} "
          f"(lipid: {lipid_count}, {100*lipid_count/len(valid_samples):.1f}%)")

    # Cap cardiolipin template samples (118 -> 20)
    CARDIOLIPIN_CAP = 20

    def classify_metabolite_template(sample):
        name, description = sample
        if name.startswith("CL(") and "cardiolipin" in description[:100].lower():
            return "cardiolipin"
        return None

    pre_cap_count = len(valid_samples)
    valid_samples = cap_template_samples(
        valid_samples, classify_metabolite_template,
        cap_per_class=CARDIOLIPIN_CAP, seed=seed
    )
    cl_after = sum(1 for name, _ in valid_samples
                   if name.startswith("CL("))
    print(f"After cardiolipin cap: {len(valid_samples)} "
          f"(removed {pre_cap_count - len(valid_samples)}, CL(*)={cl_after})")

    # Apply lipid ratio filtering (10% max)
    # Request extra samples as buffer for entity-level dedup
    DEDUP_BUFFER = 50
    random.seed(seed)
    total_needed = n_train + n_test
    filtered_samples = split_by_lipid_ratio(
        valid_samples,
        lambda x: is_lipid_compound(x[0]),  # x = (name, description)
        total_needed + DEDUP_BUFFER,
        max_lipid_ratio=0.1
    )

    # Report post-filtering lipid ratio
    filtered_lipid = sum(1 for name, _ in filtered_samples if is_lipid_compound(name))
    print(f"After lipid filtering: {len(filtered_samples)} "
          f"(lipid: {filtered_lipid}, {100*filtered_lipid/len(filtered_samples):.1f}%)")

    # Split into train/test with entity-level dedup
    train_data = filtered_samples[:n_train]
    test_data = filtered_samples[n_train:n_train + n_test]
    remaining_pool = filtered_samples[n_train + n_test:]
    train_data, test_data = deduplicate_train_test(
        train_data, test_data, remaining_pool)

    # Generate training samples
    train_samples = []
    for name, description in train_data:
        template = random.choice(COMPOUND_DESC_TEMPLATES)
        instruction = template.format(name=name)
        train_samples.append(create_sample(
            instruction, description, "compound_description", "long_answer",
            desc_source="hmdb"
        ))

    # Generate test samples
    test_samples = []
    for name, description in test_data:
        template = random.choice(COMPOUND_DESC_TEMPLATES)
        instruction = template.format(name=name)
        test_samples.append(create_sample(
            instruction, description, "compound_description", "long_answer",
            desc_source="hmdb"
        ))

    return train_samples, test_samples


def generate_pathway_descriptions(df: pd.DataFrame, n_train: int, n_test: int,
                                   seed: int) -> tuple:
    """
    Generate pathway description samples.

    Applies:
    1. Deduplication by full description text to remove copy-paste duplicates
    1b. Entity mismatch filter to remove pathways whose description mentions a different drug
    2. Lipid ratio filtering (10% max) to ensure diverse pathway representation

    Args:
        df: Pathway dataframe
        n_train: Number of training samples
        n_test: Number of test samples
        seed: Random seed

    Returns:
        Tuple of (train_samples, test_samples)
    """
    MIN_WORDS = 60
    valid_samples = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Pathway Desc"):
        pathway_name = get_text_content(row.get('name', ''))

        # Priority: SMPDB first, then KEGG
        smpdb_desc = get_text_content(row.get('smpdb_description', ''))
        kegg_desc = get_text_content(row.get('kegg_description', ''))

        if smpdb_desc:
            description = smpdb_desc
            desc_source = "smpdb"
        elif kegg_desc:
            description = kegg_desc
            desc_source = "kegg"
        else:
            continue  # Skip pathways without any description

        description = clean_description_text(description, entry_type="pathway")

        if not pathway_name or not description or word_count(description) < MIN_WORDS:
            continue
        if not is_complete_text(description):
            continue

        valid_samples.append((pathway_name, description, desc_source))

    print(f"Valid pathway samples (before dedup): {len(valid_samples)}")

    # Step 1a: Deduplicate by full description text
    # This removes copy-paste duplicates from lipid variant pathways
    seen_descs = set()
    unique_samples = []
    for pathway_name, description, desc_source in valid_samples:
        if description not in seen_descs:
            seen_descs.add(description)
            unique_samples.append((pathway_name, description, desc_source))

    # Step 1b: Filter pathway-description entity mismatches
    # Some drug action pathways share the same class-level description that
    # mentions a different drug (e.g., Captopril pathway describes Benazepril)
    ACTION_SUFFIXES = (
        ' Action Pathway', ' Metabolism Pathway', ' Metabolism',
        ' Pathway', ' pathway',
    )

    def extract_pathway_entity(pathway_name: str) -> str | None:
        """Extract drug/entity name from pathway name, or None if not applicable."""
        for suffix in ACTION_SUFFIXES:
            if pathway_name.endswith(suffix):
                entity = pathway_name[:-len(suffix)].strip()
                if entity and len(entity) > 2:
                    return entity
        return None

    pre_filter = len(unique_samples)
    entity_filtered = []
    entity_mismatch_count = 0
    for pathway_name, description, desc_source in unique_samples:
        entity = extract_pathway_entity(pathway_name)
        if entity is not None:
            # Check if entity name (or a significant part) appears in description
            desc_lower = description[:500].lower()
            entity_lower = entity.lower()
            # Accept if entity name or its first word (for multi-word entities) is found
            first_word = entity_lower.split()[0] if ' ' in entity_lower else entity_lower
            if entity_lower not in desc_lower and first_word not in desc_lower:
                entity_mismatch_count += 1
                continue
        entity_filtered.append((pathway_name, description, desc_source))
    unique_samples = entity_filtered
    if entity_mismatch_count > 0:
        print(f"Filtered {entity_mismatch_count} pathway-description entity mismatches")

    # Count lipids after deduplication
    lipid_count = sum(1 for name, _, _ in unique_samples if is_lipid_pathway(name))
    print(f"After deduplication: {len(unique_samples)} "
          f"(lipid: {lipid_count}, {100*lipid_count/len(unique_samples):.1f}%)")

    # Step 2: Cap acylcarnitine template samples (149 -> 20)
    ACYLCARNITINE_CAP = 20

    def classify_pathway_template(sample):
        pathway_name, description, desc_source = sample
        if "acylcarnitine" in pathway_name.lower():
            return "acylcarnitine"
        return None

    pre_cap_count = len(unique_samples)
    unique_samples = cap_template_samples(
        unique_samples, classify_pathway_template,
        cap_per_class=ACYLCARNITINE_CAP, seed=seed
    )
    acyl_after = sum(1 for name, _, _ in unique_samples if "acylcarnitine" in name.lower())
    print(f"After acylcarnitine cap: {len(unique_samples)} "
          f"(removed {pre_cap_count - len(unique_samples)}, acylcarnitine={acyl_after})")

    # Step 3: Apply lipid ratio filtering (10% max)
    # Request extra samples as buffer for entity-level dedup
    DEDUP_BUFFER = 30
    random.seed(seed)
    total_needed = n_train + n_test
    filtered_samples = split_by_lipid_ratio(
        unique_samples,
        lambda x: is_lipid_pathway(x[0]),  # x = (pathway_name, description, desc_source)
        total_needed + DEDUP_BUFFER,
        max_lipid_ratio=0.1
    )

    # Report post-filtering lipid ratio
    filtered_lipid = sum(1 for name, _, _ in filtered_samples if is_lipid_pathway(name))
    print(f"After lipid filtering: {len(filtered_samples)} "
          f"(lipid: {filtered_lipid}, {100*filtered_lipid/len(filtered_samples):.1f}%)")

    # Split into train/test with entity-level dedup
    train_data = filtered_samples[:n_train]
    test_data = filtered_samples[n_train:n_train + n_test]
    remaining_pool = filtered_samples[n_train + n_test:]
    train_data, test_data = deduplicate_train_test(
        train_data, test_data, remaining_pool)

    # Generate training samples
    train_samples = []
    for pathway_name, description, desc_source in train_data:
        template = random.choice(PATHWAY_DESC_TEMPLATES)
        instruction = template.format(pathway_name=pathway_name)
        train_samples.append(create_sample(
            instruction, description, "pathway_description", "long_answer",
            desc_source=desc_source
        ))

    # Generate test samples
    test_samples = []
    for pathway_name, description, desc_source in test_data:
        template = random.choice(PATHWAY_DESC_TEMPLATES)
        instruction = template.format(pathway_name=pathway_name)
        test_samples.append(create_sample(
            instruction, description, "pathway_description", "long_answer",
            desc_source=desc_source
        ))

    return train_samples, test_samples


def generate_enzyme_descriptions(df: pd.DataFrame, n_train: int, n_test: int,
                                  seed: int) -> tuple:
    """
    Generate enzyme description samples.

    Filters:
    - Must have REACTION field (6,914 enzymes)
    - Exclude "Deleted entry" and "Transferred to X"
    - COMMENT field must have >= 40 words

    Args:
        df: Enzyme dataframe
        n_train: Number of training samples
        n_test: Number of test samples
        seed: Random seed

    Returns:
        Tuple of (train_samples, test_samples)
    """
    MIN_WORDS = 40
    valid_samples = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Enzyme Desc"):
        # Filter: must have REACTION field
        if pd.isna(row.get('REACTION', None)):
            continue

        enzyme_name = get_enzyme_name(row.get('NAME', ''))
        description = get_text_content(row.get('COMMENT', ''))
        description = clean_description_text(description, entry_type="enzyme")

        if not enzyme_name or not description or word_count(description) < MIN_WORDS:
            continue
        if not is_complete_text(description):
            continue

        valid_samples.append((enzyme_name, description))

    # Description-level dedup: remove entries sharing identical COMMENT text
    seen_descs = set()
    deduped = []
    for name, desc in valid_samples:
        if desc not in seen_descs:
            seen_descs.add(desc)
            deduped.append((name, desc))
    desc_dupes = len(valid_samples) - len(deduped)
    valid_samples = deduped
    if desc_dupes > 0:
        print(f"Description dedup: removed {desc_dupes} duplicate responses")

    print(f"Valid enzyme samples: {len(valid_samples)}")

    # Random split with entity-level dedup
    random.seed(seed)
    random.shuffle(valid_samples)
    train_data = valid_samples[:n_train]
    test_data = valid_samples[n_train:n_train + n_test]
    remaining_pool = valid_samples[n_train + n_test:]
    train_data, test_data = deduplicate_train_test(
        train_data, test_data, remaining_pool)

    # Generate training samples
    train_samples = []
    for enzyme_name, description in train_data:
        template = random.choice(ENZYME_DESC_TEMPLATES)
        instruction = template.format(enzyme_name=enzyme_name)
        train_samples.append(create_sample(
            instruction, description, "enzyme_description", "long_answer",
            desc_source="enzyme"
        ))

    # Generate test samples
    test_samples = []
    for enzyme_name, description in test_data:
        template = random.choice(ENZYME_DESC_TEMPLATES)
        instruction = template.format(enzyme_name=enzyme_name)
        test_samples.append(create_sample(
            instruction, description, "enzyme_description", "long_answer",
            desc_source="enzyme"
        ))

    return train_samples, test_samples


# =============================================================================
# Main
# =============================================================================

def main():
    # Set random seed for reproducibility
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)

    # Sample counts
    N_METABOLITE_TRAIN, N_METABOLITE_TEST = 500, 500
    N_PATHWAY_TRAIN, N_PATHWAY_TEST = 300, 300
    N_ENZYME_TRAIN, N_ENZYME_TEST = 200, 200

    print("=" * 60)
    print("Understanding Data Generation")
    print("=" * 60)

    # Load data
    print(f"\nLoading compounds from: {COMPOUNDS_FILE}")
    df_compounds = pd.read_parquet(COMPOUNDS_FILE)
    print(f"  Loaded {len(df_compounds):,} compounds")

    print(f"\nLoading pathways from: {PATHWAYS_FILE}")
    df_pathways = pd.read_parquet(PATHWAYS_FILE)
    print(f"  Loaded {len(df_pathways):,} pathways")

    print(f"\nLoading enzymes from: {ENZYMES_FILE}")
    df_enzymes = pd.read_parquet(ENZYMES_FILE)
    print(f"  Loaded {len(df_enzymes):,} enzymes")

    # Output directory
    output_base = OUTPUT_DIR / "understanding"
    train_dir = output_base / "train"
    test_dir = output_base / "test"

    # Generate metabolite descriptions
    print("\n" + "-" * 40)
    print("Generating Metabolite Descriptions...")
    metabolite_train, metabolite_test = generate_metabolite_descriptions(
        df_compounds, N_METABOLITE_TRAIN, N_METABOLITE_TEST, SEED
    )
    save_samples(metabolite_train, train_dir / "metabolite_description.jsonl")
    save_samples(metabolite_test, test_dir / "metabolite_description.jsonl")
    print(f"  Train: {len(metabolite_train)}, Test: {len(metabolite_test)}")

    # Generate pathway descriptions
    print("\n" + "-" * 40)
    print("Generating Pathway Descriptions...")
    pathway_train, pathway_test = generate_pathway_descriptions(
        df_pathways, N_PATHWAY_TRAIN, N_PATHWAY_TEST, SEED
    )
    save_samples(pathway_train, train_dir / "pathway_description.jsonl")
    save_samples(pathway_test, test_dir / "pathway_description.jsonl")
    print(f"  Train: {len(pathway_train)}, Test: {len(pathway_test)}")

    # Generate enzyme descriptions
    print("\n" + "-" * 40)
    print("Generating Enzyme Descriptions...")
    enzyme_train, enzyme_test = generate_enzyme_descriptions(
        df_enzymes, N_ENZYME_TRAIN, N_ENZYME_TEST, SEED
    )
    save_samples(enzyme_train, train_dir / "enzyme_description.jsonl")
    save_samples(enzyme_test, test_dir / "enzyme_description.jsonl")
    print(f"  Train: {len(enzyme_train)}, Test: {len(enzyme_test)}")

    # Summary
    total_train = len(metabolite_train) + len(pathway_train) + len(enzyme_train)
    total_test = len(metabolite_test) + len(pathway_test) + len(enzyme_test)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Output directory: {output_base}")
    print(f"\nTrain samples:")
    print(f"  - Metabolite: {len(metabolite_train)}")
    print(f"  - Pathway: {len(pathway_train)}")
    print(f"  - Enzyme: {len(enzyme_train)}")
    print(f"  - Total: {total_train}")
    print(f"\nTest samples:")
    print(f"  - Metabolite: {len(metabolite_test)}")
    print(f"  - Pathway: {len(pathway_test)}")
    print(f"  - Enzyme: {len(enzyme_test)}")
    print(f"  - Total: {total_test}")
    print(f"\nGrand Total: {total_train + total_test}")


if __name__ == "__main__":
    main()
