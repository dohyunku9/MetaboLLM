"""
Classification task data generation for Metabolite LLM instruction tuning.

Generates MCQA (4-choice) classification data for 4 task types:
- class_from_metabolite_mcqa: metabolite → class (400/400)
- metabolite_from_class_mcqa: class → metabolite (100/100)
- class_from_reaction_mcqa: reaction → class (400/400)
- reaction_from_class_mcqa: class → reaction (100/100)

Supports both level_1 and level_2 classifications with 50/50 random selection
when both levels are available for an entity.

Usage:
    python src/llm/data/instruct/1-3_create_class_identification_data.py
"""

import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

# Import prompt templates
from llm.data.instruct.user_prompt import (
    METABOLITE_CLASS_MCQA_TEMPLATES,
    REACTION_CLASS_MCQA_TEMPLATES,
    METABOLITE_FROM_CLASS_MCQA_TEMPLATES,
    REACTION_FROM_CLASS_MCQA_TEMPLATES,
)
# Import shared utilities
from llm.data.instruct.utils import (
    get_clean_compound_name,
    create_sample,
    save_samples,
    format_mcqa_options,
    is_lipid_compound,
    split_by_lipid_ratio,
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
REACTIONS_FILE = Path(os.getenv(
    "REACTIONS_FILE",
    str(DATA_DIR / "metabolite_db/combined_reactions.parquet")
))
OUTPUT_DIR = Path(os.getenv(
    "INSTRUCT_DATA_DIR",
    str(DATA_DIR / "llm/instruct")
))

def _has_substring_conflict(a: str, b: str) -> bool:
    """Check if two class names have a substring relationship (case-insensitive)."""
    al, bl = a.lower(), b.lower()
    return al in bl or bl in al


def _sample_class_distractors(correct_class: str, class_pool: list, n: int = 3) -> list | None:
    """Sample n distractor classes with no pairwise substring conflicts.

    Filters out classes that conflict with the correct class, then
    greedily samples distractors ensuring no pair conflicts.

    Returns None if insufficient non-conflicting distractors available.
    """
    # Filter classes conflicting with correct answer
    candidates = [
        c for c in class_pool
        if c != correct_class and not _has_substring_conflict(c, correct_class)
    ]
    if len(candidates) < n:
        return None

    # Greedy sampling: pick random candidates, reject if conflicts with already-selected
    random.shuffle(candidates)
    selected = []
    for c in candidates:
        if all(not _has_substring_conflict(c, s) for s in selected):
            selected.append(c)
            if len(selected) == n:
                return selected
    return None


# =============================================================================
# Task Generators
# =============================================================================

def generate_metabolite_tasks(df_compounds: pd.DataFrame,
                              n_class_from_train: int, n_class_from_test: int,
                              n_from_class_train: int, n_from_class_test: int,
                              seed: int) -> tuple:
    """Generate metabolite classification MCQA samples for both directions.

    Supports both meta_level_1 and meta_level_2:
    - If only level_1 available → use level_1
    - If only level_2 available → use level_2
    - If both available → 50/50 random selection

    Returns:
        Tuple of (class_from_train, class_from_test, from_class_train, from_class_test)
    """
    print("\n  Processing metabolite classification (both levels)...")

    df = df_compounds.copy()

    # Filter: require at least one level
    has_level_1 = df['meta_level_1'].notna() & (df['meta_level_1'] != '')
    has_level_2 = df['meta_level_2'].notna() & (df['meta_level_2'] != '')
    df = df[has_level_1 | has_level_2].copy()
    print(f"    With at least one level: {len(df)}")

    # Build records with name and both levels
    records = []
    for idx, row in df.iterrows():
        name = get_clean_compound_name(row)
        if not name:
            continue

        level_1 = row['meta_level_1'] if pd.notna(row['meta_level_1']) and row['meta_level_1'] != '' else None
        level_2 = row['meta_level_2'] if pd.notna(row['meta_level_2']) and row['meta_level_2'] != '' else None

        records.append({
            'name': name,
            'level_1': level_1,
            'level_2': level_2,
        })

    df_ready = pd.DataFrame(records)
    print(f"    With valid names: {len(df_ready)}")

    # Build class pools for each level
    level_1_classes = sorted([c for c in df_ready['level_1'].dropna().unique().tolist() if c])
    level_2_classes = sorted([c for c in df_ready['level_2'].dropna().unique().tolist() if c])
    print(f"    Level 1 classes: {len(level_1_classes)}")
    print(f"    Level 2 classes: {len(level_2_classes)}")

    # Build metabolites by class for reverse task
    metabolites_by_level1 = defaultdict(list)
    metabolites_by_level2 = defaultdict(list)
    for idx, row in df_ready.iterrows():
        if row['level_1']:
            metabolites_by_level1[row['level_1']].append((idx, row['name']))
        if row['level_2']:
            metabolites_by_level2[row['level_2']].append((idx, row['name']))

    # Shuffle and split into train/test pools (entity-level split)
    random.seed(seed)
    all_indices = df_ready.index.tolist()
    random.shuffle(all_indices)
    mid = len(all_indices) // 2
    train_pool_idx = all_indices[:mid]
    test_pool_idx = all_indices[mid:]

    # Apply lipid ratio filtering
    def is_lipid_record(idx):
        return is_lipid_compound(df_ready.loc[idx, 'name'])

    train_pool_idx = split_by_lipid_ratio(
        train_pool_idx, is_lipid_record,
        (n_class_from_train + n_from_class_train) * 2,
        max_lipid_ratio=0.2
    )
    test_pool_idx = split_by_lipid_ratio(
        test_pool_idx, is_lipid_record,
        (n_class_from_test + n_from_class_test) * 2,
        max_lipid_ratio=0.2
    )

    # Report lipid ratios
    train_lipid = sum(1 for i in train_pool_idx if is_lipid_record(i))
    test_lipid = sum(1 for i in test_pool_idx if is_lipid_record(i))
    print(f"    Train pool: {len(train_pool_idx)} "
          f"(lipid: {train_lipid}, {100*train_lipid/max(len(train_pool_idx),1):.1f}%)")
    print(f"    Test pool: {len(test_pool_idx)} "
          f"(lipid: {test_lipid}, {100*test_lipid/max(len(test_pool_idx),1):.1f}%)")

    # Get all metabolite names by level (for reverse task distractors)
    all_metabolites_level1 = [(idx, row['name']) for idx, row in df_ready.iterrows() if row['level_1']]
    all_metabolites_level2 = [(idx, row['name']) for idx, row in df_ready.iterrows() if row['level_2']]

    # Helper to select level for an entity
    def select_level(row):
        has_l1 = row['level_1'] is not None
        has_l2 = row['level_2'] is not None
        if has_l1 and has_l2:
            return 'level_1' if random.random() < 0.5 else 'level_2'
        elif has_l1:
            return 'level_1'
        else:
            return 'level_2'

    # -------------------------------------------------------------------------
    # Task 1: class_from_metabolite (metabolite → class)
    # -------------------------------------------------------------------------
    def _generate_class_from_metabolite(pool_idx, n_samples, split_name):
        samples = []
        pool_copy = pool_idx.copy()
        random.shuffle(pool_copy)
        for idx in tqdm(pool_copy, desc=f"class_from_metabolite ({split_name})"):
            if len(samples) >= n_samples:
                break
            row = df_ready.loc[idx]
            name = row['name']

            # Select level
            level = select_level(row)
            if level == 'level_1':
                correct_class = row['level_1']
                class_pool = level_1_classes
            else:
                correct_class = row['level_2']
                class_pool = level_2_classes

            # CLS-1/10 fix: sample distractors with no pairwise substring conflicts
            distractors = _sample_class_distractors(correct_class, class_pool)
            if distractors is None:
                continue

            options = [correct_class] + distractors
            input_text, correct_label = format_mcqa_options(options, correct_idx=0)
            if input_text is None:
                continue

            template = random.choice(METABOLITE_CLASS_MCQA_TEMPLATES)
            instruction = template.format(name=name)
            samples.append(create_sample(
                instruction, correct_label, "class_from_metabolite_mcqa", "mcqa",
                input_text, class_label=correct_class, class_level=level
            ))
        return samples

    # -------------------------------------------------------------------------
    # Task 2: metabolite_from_class (class → metabolite)
    # -------------------------------------------------------------------------
    def _generate_metabolite_from_class(pool_idx, n_samples, split_name):
        samples = []
        pool_set = set(pool_idx)  # For checking if metabolite is in this split
        used_metabolites = set()  # Track used metabolites to avoid duplicates

        # Build list of (class_name, level) pairs to sample from
        class_candidates = []
        for cls in level_1_classes:
            # Only include classes that have metabolites in this pool
            pool_metabolites = [(i, n) for i, n in metabolites_by_level1[cls] if i in pool_set]
            if len(pool_metabolites) >= 1:
                class_candidates.append((cls, 'level_1', pool_metabolites))
        for cls in level_2_classes:
            pool_metabolites = [(i, n) for i, n in metabolites_by_level2[cls] if i in pool_set]
            if len(pool_metabolites) >= 1:
                class_candidates.append((cls, 'level_2', pool_metabolites))

        # Keep cycling through candidates until we reach target or exhaust options
        max_iterations = n_samples * 3  # Safety limit
        iteration = 0
        candidate_idx = 0

        random.shuffle(class_candidates)

        with tqdm(total=n_samples, desc=f"metabolite_from_class ({split_name})") as pbar:
            while len(samples) < n_samples and iteration < max_iterations:
                iteration += 1
                cls, level, pool_metabolites = class_candidates[candidate_idx]
                candidate_idx = (candidate_idx + 1) % len(class_candidates)

                # Get unused metabolites from this class
                available = [(i, n) for i, n in pool_metabolites if n not in used_metabolites]
                if not available:
                    continue

                # Correct answer: random metabolite from this class (in pool, unused)
                correct_idx, correct_name = random.choice(available)

                # Distractors: 3 metabolites NOT in this class (from same level, in pool)
                if level == 'level_1':
                    all_metabolites = all_metabolites_level1
                    metabolites_in_class = set(n for _, n in metabolites_by_level1[cls])
                else:
                    all_metabolites = all_metabolites_level2
                    metabolites_in_class = set(n for _, n in metabolites_by_level2[cls])

                other_metabolites = [(i, n) for i, n in all_metabolites
                                     if n not in metabolites_in_class and i in pool_set]
                if len(other_metabolites) < 3:
                    continue

                # CLS-2/9 fix: stratified distractor sampling (lipid/non-lipid mix)
                correct_is_lipid = is_lipid_compound(correct_name)
                lipid_dist = [(i, n) for i, n in other_metabolites if is_lipid_compound(n)]
                non_lipid_dist = [(i, n) for i, n in other_metabolites if not is_lipid_compound(n)]

                if correct_is_lipid:
                    same_pool, diff_pool = lipid_dist, non_lipid_dist
                else:
                    same_pool, diff_pool = non_lipid_dist, lipid_dist

                if len(same_pool) >= 1 and len(diff_pool) >= 1:
                    d_same = random.sample(same_pool, 1)
                    d_diff = random.sample(diff_pool, 1)
                    remaining = [d for d in other_metabolites if d not in d_same and d not in d_diff]
                    d_rest = random.sample(remaining, 1) if remaining else []
                    distractors = d_same + d_diff + d_rest
                else:
                    distractors = random.sample(other_metabolites, 3)

                distractor_names = [n for _, n in distractors]

                options = [correct_name] + distractor_names
                input_text, correct_label = format_mcqa_options(options, correct_idx=0)
                if input_text is None:
                    continue

                template = random.choice(METABOLITE_FROM_CLASS_MCQA_TEMPLATES)
                instruction = template.format(class_name=cls)
                samples.append(create_sample(
                    instruction, correct_label, "metabolite_from_class_mcqa", "mcqa",
                    input_text, class_label=cls, class_level=level
                ))
                used_metabolites.add(correct_name)
                pbar.update(1)

        return samples

    # Generate all samples
    class_from_train = _generate_class_from_metabolite(train_pool_idx, n_class_from_train, "train")
    class_from_test = _generate_class_from_metabolite(test_pool_idx, n_class_from_test, "test")
    from_class_train = _generate_metabolite_from_class(train_pool_idx, n_from_class_train, "train")
    from_class_test = _generate_metabolite_from_class(test_pool_idx, n_from_class_test, "test")

    return class_from_train, class_from_test, from_class_train, from_class_test


def generate_reaction_tasks(df: pd.DataFrame,
                            n_class_from_train: int, n_class_from_test: int,
                            n_from_class_train: int, n_from_class_test: int,
                            seed: int) -> tuple:
    """Generate reaction classification MCQA samples for both directions.

    Supports both level_1 and level_2:
    - If only level_1 available → use level_1
    - If only level_2 available → use level_2
    - If both available → 50/50 random selection

    Returns:
        Tuple of (class_from_train, class_from_test, from_class_train, from_class_test)
    """
    print("\n  Processing reaction classification (both levels)...")

    df = df.copy()

    # Filter: require at least one level and valid DEFINITION
    has_level_1 = df['level_1'].notna() & (df['level_1'] != '')
    has_level_2 = df['level_2'].notna() & (df['level_2'] != '')
    df = df[(has_level_1 | has_level_2)].copy()
    print(f"    With at least one level: {len(df)}")

    df = df[df['DEFINITION'].notna() & (df['DEFINITION'] != '')].copy()
    print(f"    With valid DEFINITION: {len(df)}")

    # Build records
    records = []
    for idx, row in df.iterrows():
        level_1 = row['level_1'] if pd.notna(row['level_1']) and row['level_1'] != '' else None
        level_2 = row['level_2'] if pd.notna(row['level_2']) and row['level_2'] != '' else None

        records.append({
            'orig_idx': idx,
            'definition': row['DEFINITION'],
            'level_1': level_1,
            'level_2': level_2,
        })

    df_ready = pd.DataFrame(records)
    print(f"    Total records: {len(df_ready)}")

    # Build class pools for each level
    level_1_classes = sorted([c for c in df_ready['level_1'].dropna().unique().tolist() if c])
    level_2_classes = sorted([c for c in df_ready['level_2'].dropna().unique().tolist() if c])
    print(f"    Level 1 classes: {len(level_1_classes)}")
    print(f"    Level 2 classes: {len(level_2_classes)}")

    # Build reactions by class for reverse task
    reactions_by_level1 = defaultdict(list)
    reactions_by_level2 = defaultdict(list)
    for idx, row in df_ready.iterrows():
        if row['level_1']:
            reactions_by_level1[row['level_1']].append((idx, row['definition']))
        if row['level_2']:
            reactions_by_level2[row['level_2']].append((idx, row['definition']))

    # Shuffle and split into train/test pools
    random.seed(seed)
    all_indices = df_ready.index.tolist()
    random.shuffle(all_indices)
    mid = len(all_indices) // 2
    train_pool_idx = all_indices[:mid]
    test_pool_idx = all_indices[mid:]

    print(f"    Train pool: {len(train_pool_idx)}")
    print(f"    Test pool: {len(test_pool_idx)}")

    # Get all reactions by level (for reverse task distractors)
    all_reactions_level1 = [(idx, row['definition']) for idx, row in df_ready.iterrows() if row['level_1']]
    all_reactions_level2 = [(idx, row['definition']) for idx, row in df_ready.iterrows() if row['level_2']]

    # Helper to select level for an entity
    def select_level(row):
        has_l1 = row['level_1'] is not None
        has_l2 = row['level_2'] is not None
        if has_l1 and has_l2:
            return 'level_1' if random.random() < 0.5 else 'level_2'
        elif has_l1:
            return 'level_1'
        else:
            return 'level_2'

    # -------------------------------------------------------------------------
    # Task 1: class_from_reaction (reaction → class)
    # -------------------------------------------------------------------------
    def _generate_class_from_reaction(pool_idx, n_samples, split_name):
        samples = []
        pool_copy = pool_idx.copy()
        random.shuffle(pool_copy)
        for idx in tqdm(pool_copy, desc=f"class_from_reaction ({split_name})"):
            if len(samples) >= n_samples:
                break
            row = df_ready.loc[idx]
            reaction_def = row['definition']

            # Select level
            level = select_level(row)
            if level == 'level_1':
                correct_class = row['level_1']
                class_pool = level_1_classes
            else:
                correct_class = row['level_2']
                class_pool = level_2_classes

            # CLS-1/10 fix: sample distractors with no pairwise substring conflicts
            distractors = _sample_class_distractors(correct_class, class_pool)
            if distractors is None:
                continue

            options = [correct_class] + distractors
            input_text, correct_label = format_mcqa_options(options, correct_idx=0)
            if input_text is None:
                continue

            template = random.choice(REACTION_CLASS_MCQA_TEMPLATES)
            instruction = template.format(reaction_name=reaction_def)
            samples.append(create_sample(
                instruction, correct_label, "class_from_reaction_mcqa", "mcqa",
                input_text, class_label=correct_class, class_level=level
            ))
        return samples

    # -------------------------------------------------------------------------
    # Task 2: reaction_from_class (class → reaction)
    # -------------------------------------------------------------------------
    def _generate_reaction_from_class(pool_idx, n_samples, split_name):
        samples = []
        pool_set = set(pool_idx)
        used_reactions = set()  # Track used reactions to avoid duplicates

        # Build list of (class_name, level) pairs to sample from
        class_candidates = []
        for cls in level_1_classes:
            pool_reactions = [(i, d) for i, d in reactions_by_level1[cls] if i in pool_set]
            if len(pool_reactions) >= 1:
                class_candidates.append((cls, 'level_1', pool_reactions))
        for cls in level_2_classes:
            pool_reactions = [(i, d) for i, d in reactions_by_level2[cls] if i in pool_set]
            if len(pool_reactions) >= 1:
                class_candidates.append((cls, 'level_2', pool_reactions))

        # Keep cycling through candidates until we reach target or exhaust options
        max_iterations = n_samples * 3  # Safety limit
        iteration = 0
        candidate_idx = 0

        random.shuffle(class_candidates)

        with tqdm(total=n_samples, desc=f"reaction_from_class ({split_name})") as pbar:
            while len(samples) < n_samples and iteration < max_iterations:
                iteration += 1
                cls, level, pool_reactions = class_candidates[candidate_idx]
                candidate_idx = (candidate_idx + 1) % len(class_candidates)

                # Get unused reactions from this class
                available = [(i, d) for i, d in pool_reactions if d not in used_reactions]
                if not available:
                    continue

                # Correct answer: random reaction from this class (in pool, unused)
                correct_idx, correct_def = random.choice(available)

                # Distractors: 3 reactions NOT in this class (from same level, in pool)
                if level == 'level_1':
                    all_reactions = all_reactions_level1
                    reactions_in_class = set(d for _, d in reactions_by_level1[cls])
                else:
                    all_reactions = all_reactions_level2
                    reactions_in_class = set(d for _, d in reactions_by_level2[cls])

                other_reactions = [(i, d) for i, d in all_reactions
                                   if d not in reactions_in_class and i in pool_set]
                if len(other_reactions) < 3:
                    continue
                distractors = random.sample(other_reactions, 3)
                distractor_defs = [d for _, d in distractors]

                options = [correct_def] + distractor_defs
                input_text, correct_label = format_mcqa_options(options, correct_idx=0)
                if input_text is None:
                    continue

                template = random.choice(REACTION_FROM_CLASS_MCQA_TEMPLATES)
                instruction = template.format(class_name=cls)
                samples.append(create_sample(
                    instruction, correct_label, "reaction_from_class_mcqa", "mcqa",
                    input_text, class_label=cls, class_level=level
                ))
                used_reactions.add(correct_def)
                pbar.update(1)

        return samples

    # Generate all samples
    class_from_train = _generate_class_from_reaction(train_pool_idx, n_class_from_train, "train")
    class_from_test = _generate_class_from_reaction(test_pool_idx, n_class_from_test, "test")
    from_class_train = _generate_reaction_from_class(train_pool_idx, n_from_class_train, "train")
    from_class_test = _generate_reaction_from_class(test_pool_idx, n_from_class_test, "test")

    return class_from_train, class_from_test, from_class_train, from_class_test


# =============================================================================
# Main
# =============================================================================

def main():
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)

    # Sample counts
    N_CLASS_FROM_METABOLITE_TRAIN, N_CLASS_FROM_METABOLITE_TEST = 400, 400
    N_METABOLITE_FROM_CLASS_TRAIN, N_METABOLITE_FROM_CLASS_TEST = 100, 100
    N_CLASS_FROM_REACTION_TRAIN, N_CLASS_FROM_REACTION_TEST = 400, 400
    N_REACTION_FROM_CLASS_TRAIN, N_REACTION_FROM_CLASS_TEST = 100, 100

    print("=" * 60)
    print("Classification Data Generation (with level_1 and level_2)")
    print("=" * 60)

    # =========================================================================
    # Load data
    # =========================================================================
    print(f"\nLoading combined compounds: {COMPOUNDS_FILE}")
    df_compounds = pd.read_parquet(COMPOUNDS_FILE)
    print(f"  Loaded {len(df_compounds):,} compounds")

    print(f"\nLoading reactions: {REACTIONS_FILE}")
    df_reaction = pd.read_parquet(REACTIONS_FILE)
    print(f"  Loaded {len(df_reaction):,} reactions")

    # Output directory
    output_base = OUTPUT_DIR / "classification"
    train_dir = output_base / "train"
    test_dir = output_base / "test"

    # =========================================================================
    # Generate tasks
    # =========================================================================

    # 1. Metabolite tasks
    print("\n" + "-" * 40)
    print("Generating Metabolite Classification Tasks...")
    (class_from_metabolite_train, class_from_metabolite_test,
     metabolite_from_class_train, metabolite_from_class_test) = generate_metabolite_tasks(
        df_compounds,
        N_CLASS_FROM_METABOLITE_TRAIN, N_CLASS_FROM_METABOLITE_TEST,
        N_METABOLITE_FROM_CLASS_TRAIN, N_METABOLITE_FROM_CLASS_TEST,
        SEED
    )
    save_samples(class_from_metabolite_train, train_dir / "class_from_metabolite_mcqa.jsonl")
    save_samples(class_from_metabolite_test, test_dir / "class_from_metabolite_mcqa.jsonl")
    save_samples(metabolite_from_class_train, train_dir / "metabolite_from_class_mcqa.jsonl")
    save_samples(metabolite_from_class_test, test_dir / "metabolite_from_class_mcqa.jsonl")
    print(f"  class_from_metabolite - Train: {len(class_from_metabolite_train)}, Test: {len(class_from_metabolite_test)}")
    print(f"  metabolite_from_class - Train: {len(metabolite_from_class_train)}, Test: {len(metabolite_from_class_test)}")

    # 2. Reaction tasks
    print("\n" + "-" * 40)
    print("Generating Reaction Classification Tasks...")
    (class_from_reaction_train, class_from_reaction_test,
     reaction_from_class_train, reaction_from_class_test) = generate_reaction_tasks(
        df_reaction,
        N_CLASS_FROM_REACTION_TRAIN, N_CLASS_FROM_REACTION_TEST,
        N_REACTION_FROM_CLASS_TRAIN, N_REACTION_FROM_CLASS_TEST,
        SEED
    )
    save_samples(class_from_reaction_train, train_dir / "class_from_reaction_mcqa.jsonl")
    save_samples(class_from_reaction_test, test_dir / "class_from_reaction_mcqa.jsonl")
    save_samples(reaction_from_class_train, train_dir / "reaction_from_class_mcqa.jsonl")
    save_samples(reaction_from_class_test, test_dir / "reaction_from_class_mcqa.jsonl")
    print(f"  class_from_reaction - Train: {len(class_from_reaction_train)}, Test: {len(class_from_reaction_test)}")
    print(f"  reaction_from_class - Train: {len(reaction_from_class_train)}, Test: {len(reaction_from_class_test)}")

    # =========================================================================
    # Summary
    # =========================================================================
    total_train = (len(class_from_metabolite_train) + len(metabolite_from_class_train) +
                   len(class_from_reaction_train) + len(reaction_from_class_train))
    total_test = (len(class_from_metabolite_test) + len(metabolite_from_class_test) +
                  len(class_from_reaction_test) + len(reaction_from_class_test))

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Output directory: {output_base}")
    print(f"\nTrain samples:")
    print(f"  - class_from_metabolite: {len(class_from_metabolite_train)}")
    print(f"  - metabolite_from_class: {len(metabolite_from_class_train)}")
    print(f"  - class_from_reaction: {len(class_from_reaction_train)}")
    print(f"  - reaction_from_class: {len(reaction_from_class_train)}")
    print(f"  - Total: {total_train}")
    print(f"\nTest samples:")
    print(f"  - class_from_metabolite: {len(class_from_metabolite_test)}")
    print(f"  - metabolite_from_class: {len(metabolite_from_class_test)}")
    print(f"  - class_from_reaction: {len(class_from_reaction_test)}")
    print(f"  - reaction_from_class: {len(reaction_from_class_test)}")
    print(f"  - Total: {total_test}")
    print(f"\nGrand Total: {total_train + total_test}")

    # Print class level distributions
    print("\n" + "=" * 60)
    print("CLASS LEVEL DISTRIBUTIONS")
    print("=" * 60)

    all_samples = [
        ("class_from_metabolite", class_from_metabolite_train + class_from_metabolite_test),
        ("metabolite_from_class", metabolite_from_class_train + metabolite_from_class_test),
        ("class_from_reaction", class_from_reaction_train + class_from_reaction_test),
        ("reaction_from_class", reaction_from_class_train + reaction_from_class_test),
    ]

    for task_name, samples in all_samples:
        level_counts = {'level_1': 0, 'level_2': 0}
        for s in samples:
            level = s.get('class_level', 'unknown')
            if level in level_counts:
                level_counts[level] += 1
        print(f"\n{task_name} ({len(samples)} total):")
        print(f"  level_1: {level_counts['level_1']} ({100*level_counts['level_1']/max(len(samples),1):.1f}%)")
        print(f"  level_2: {level_counts['level_2']} ({100*level_counts['level_2']/max(len(samples),1):.1f}%)")

    # Print class distributions (top 10)
    print("\n" + "=" * 60)
    print("CLASS DISTRIBUTIONS (Top 10)")
    print("=" * 60)

    for task_name, samples in all_samples:
        class_counts = {}
        for s in samples:
            cls = s.get('class_label', 'unknown')
            class_counts[cls] = class_counts.get(cls, 0) + 1
        print(f"\n{task_name} ({len(class_counts)} unique classes):")
        for cls, cnt in sorted(class_counts.items(), key=lambda x: -x[1])[:10]:
            print(f"  {cls}: {cnt}")
        if len(class_counts) > 10:
            print(f"  ... and {len(class_counts) - 10} more classes")


if __name__ == "__main__":
    main()
