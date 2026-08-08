"""
Analyze description length distribution in compound and pathway parquet files.

Usage:
    python src/llm/data/instruct/analyze_description_length.py
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

# Load environment variables
load_dotenv()


def extract_text(val):
    """Extract text from value (handles array/list types)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, (list, np.ndarray)):
        # Join array elements into single string
        return " ".join(str(item) for item in val).strip()
    return str(val).strip()


def analyze_description(series: pd.Series, name: str, total_rows: int):
    """Analyze a single description column."""
    # Drop NA values
    valid = series.dropna()

    # Extract text from arrays/lists
    valid_text = valid.apply(extract_text)
    # Filter out empty strings
    valid_text = valid_text[valid_text.str.len() > 0]

    # Calculate lengths
    char_lengths = valid_text.str.len()
    word_counts = valid_text.str.split().str.len()

    print(f"\n{'='*60}")
    print(f"{name}")
    print(f"{'='*60}")
    print(f"Total rows: {total_rows}")
    print(f"Non-NA values: {len(valid)} ({len(valid)/total_rows*100:.1f}%)")
    print(f"With text (after array extraction): {len(valid_text)} ({len(valid_text)/total_rows*100:.1f}%)")
    print(f"Empty/Missing: {total_rows - len(valid_text)} ({(total_rows - len(valid_text))/total_rows*100:.1f}%)")

    if len(valid_text) == 0:
        print("No valid descriptions to analyze")
        return

    # Character length stats
    print(f"\n[Character Length Statistics]")
    print(f"  Min: {char_lengths.min()}")
    print(f"  Max: {char_lengths.max()}")
    print(f"  Mean: {char_lengths.mean():.1f}")
    print(f"  Median: {char_lengths.median():.1f}")
    print(f"  Std: {char_lengths.std():.1f}")

    # Word count stats
    print(f"\n[Word Count Statistics]")
    print(f"  Min: {word_counts.min()}")
    print(f"  Max: {word_counts.max()}")
    print(f"  Mean: {word_counts.mean():.1f}")
    print(f"  Median: {word_counts.median():.1f}")
    print(f"  Std: {word_counts.std():.1f}")

    # Percentiles
    print(f"\n[Percentiles (Characters / Words)]")
    for p in [10, 25, 50, 75, 90, 95, 99]:
        char_p = np.percentile(char_lengths, p)
        word_p = np.percentile(word_counts, p)
        print(f"  {p}th: {char_p:.0f} chars / {word_p:.0f} words")

    # Thresholds
    print(f"\n[Samples Meeting Thresholds]")
    thresholds = [
        ("Char >= 100", char_lengths >= 100),
        ("Char >= 500", char_lengths >= 500),
        ("Char >= 1000", char_lengths >= 1000),
        ("Char >= 1200", char_lengths >= 1200),
        ("Words >= 50", word_counts >= 50),
        ("Words >= 100", word_counts >= 100),
        ("Words >= 200", word_counts >= 200),
    ]

    for label, mask in thresholds:
        count = mask.sum()
        pct = mask.mean() * 100
        print(f"  {label}: {count:,} ({pct:.1f}%)")

    # Sample values
    print(f"\n[Sample Values (first 10)]")
    for i, val in enumerate(valid_text.head(10)):
        preview = val[:100] + "..." if len(val) > 100 else val
        print(f"  {i}: (len={len(val)}) {preview}")

    # Value distribution (for short values)
    if char_lengths.median() < 50:
        print(f"\n[Value Counts (top 20)]")
        print(valid_text.value_counts().head(20))


def analyze_compound_description_combinations(compounds: pd.DataFrame):
    """Analyze combinations of HMDB and PubChem descriptions."""
    print(f"\n{'='*60}")
    print(f"Compound Description Combinations")
    print(f"{'='*60}")

    total = len(compounds)

    # Extract text
    hmdb_text = compounds["hmdb_description"].apply(extract_text)
    pubchem_text = compounds["pubchem_description"].apply(extract_text)

    # Has text (non-empty)
    has_hmdb = hmdb_text.str.len() > 0
    has_pubchem = pubchem_text.str.len() > 0

    # Calculate combinations
    both = (has_hmdb & has_pubchem).sum()
    hmdb_only = (has_hmdb & ~has_pubchem).sum()
    pubchem_only = (~has_hmdb & has_pubchem).sum()
    neither = (~has_hmdb & ~has_pubchem).sum()

    print(f"\nTotal compounds: {total:,}")
    print(f"\n[Combination Statistics]")
    print(f"  Both HMDB & PubChem:  {both:>8,} ({both/total*100:>5.1f}%)")
    print(f"  HMDB only:            {hmdb_only:>8,} ({hmdb_only/total*100:>5.1f}%)")
    print(f"  PubChem only:         {pubchem_only:>8,} ({pubchem_only/total*100:>5.1f}%)")
    print(f"  Neither:              {neither:>8,} ({neither/total*100:>5.1f}%)")
    print(f"  ----------------------------------------")
    print(f"  At least one:         {both + hmdb_only + pubchem_only:>8,} ({(both + hmdb_only + pubchem_only)/total*100:>5.1f}%)")


def main():
    # Data paths (from .env)
    data_dir = Path(os.getenv(
        "METABOLITE_DATA_DIR",
        "data"
    ))
    compounds_path = Path(os.getenv(
        "COMPOUNDS_FILE",
        str(data_dir / "metabolite_db/combined_compounds.parquet")
    ))
    pathways_path = Path(os.getenv(
        "PATHWAYS_FILE",
        str(data_dir / "metabolite_db/combined_pathways.parquet")
    ))

    # Collect analysis tasks
    tasks = []
    compounds = None

    # Load compounds
    if compounds_path.exists():
        print("Loading compounds...")
        compounds = pd.read_parquet(compounds_path)
        total_compounds = len(compounds)
        print(f"Loaded compounds: {total_compounds:,} rows")

        if "hmdb_description" in compounds.columns:
            tasks.append((compounds["hmdb_description"], "HMDB Description (Compound)", total_compounds))
        if "pubchem_description" in compounds.columns:
            tasks.append((compounds["pubchem_description"], "PubChem Description (Compound)", total_compounds))
    else:
        print(f"Compounds file not found: {compounds_path}")

    # Load pathways
    if pathways_path.exists():
        print("Loading pathways...")
        pathways = pd.read_parquet(pathways_path)
        total_pathways = len(pathways)
        print(f"Loaded pathways: {total_pathways:,} rows")

        if "description" in pathways.columns:
            tasks.append((pathways["description"], "Pathway Description", total_pathways))
    else:
        print(f"Pathways file not found: {pathways_path}")

    # Run analysis with progress bar
    for series, name, total_rows in tqdm(tasks, desc="Analyzing descriptions"):
        analyze_description(series, name, total_rows)

    # Compound description combinations
    if compounds is not None and "hmdb_description" in compounds.columns and "pubchem_description" in compounds.columns:
        analyze_compound_description_combinations(compounds)


if __name__ == "__main__":
    main()
