"""
CPT Data Cleaning Module

This module provides functions to clean CPT (Continued Pre-Training) data.

Cleaning targets:
- Boilerplate text: repetitive template paragraphs (cardiolipin, phospholipid, etc.)
- Reference identifiers: PMID, EC, [n], MD refs
- Placeholder text: "not found", "has data available"
- Truncated words: incomplete words at sentence boundaries
- Spacing issues: double spaces, trailing whitespace

Usage:
    from clean_cpt_data import clean_cpt_text, clean_jsonl_file

    # Clean a single text entry
    cleaned = clean_cpt_text(text, entry_type="compound")

    # Clean an entire JSONL file in place
    clean_jsonl_file("path/to/file.jsonl")
"""

import json
import random
from pathlib import Path
from typing import Optional

# Import shared cleaning helpers from shared_utils
from llm.data.shared_utils import (
    clean_boilerplate,
    remove_pmid_references,
    remove_ec_references,
    remove_md_references,
    remove_bracket_citations,
    clean_references,
    remove_not_found_placeholder,
    remove_data_available_ending,
    clean_placeholders,
    strip_html_tags,
    fix_spacing,
    fix_truncated_words,
)


# ============================================
# MASTER CLEANING FUNCTION
# ============================================

def clean_cpt_text(text: str, entry_type: str = "compound") -> str:
    """
    Apply all cleaning functions to a text entry.

    Cleaning steps:
    - Boilerplate removal (compounds only): removes repetitive template text
    - Reference removal (all types): removes PMID, EC, bracket citations, MD refs
    - Placeholder removal (all types): removes "not found", "has data available"
    - Truncated word fixing (all types): fixes words cut off mid-sentence
    - Spacing normalization (all types): fixes double spaces, etc.

    Args:
        text: The text to clean
        entry_type: "compound", "pathway", or "reaction"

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

    # Problem 4: Fix truncated words (all types)
    text = fix_truncated_words(text)

    # Fix spacing issues
    text = fix_spacing(text)

    return text


# ============================================
# JSONL FILE PROCESSING
# ============================================

def clean_jsonl_file(input_path: str, output_path: Optional[str] = None) -> dict:
    """
    Clean a JSONL file and write results.

    Args:
        input_path: Path to input JSONL file
        output_path: Path to output file (if None, overwrites input)

    Returns:
        Dictionary with cleaning statistics
    """
    input_path = Path(input_path)
    output_path = Path(output_path) if output_path else input_path

    # Read all entries
    entries = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))

    # Reset random seed for reproducibility
    random.seed(42)

    # Clean entries
    cleaned_entries = []
    stats = {
        'total': len(entries),
        'cleaned': 0,
    }

    for entry in entries:
        original_text = entry.get('text', '')
        entry_type = entry.get('type', 'compound')

        cleaned_text = clean_cpt_text(original_text, entry_type=entry_type)

        if cleaned_text != original_text:
            stats['cleaned'] += 1

        entry['text'] = cleaned_text
        cleaned_entries.append(entry)

    # Write output
    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in cleaned_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    return stats


def clean_all_cpt_files(cpt_dir: str) -> dict:
    """
    Clean all CPT JSONL files in a directory.

    Args:
        cpt_dir: Path to directory containing JSONL files

    Returns:
        Dictionary with statistics for each file
    """
    cpt_dir = Path(cpt_dir)
    all_stats = {}

    files_to_clean = [
        'compound_data.jsonl',
        'pathway_data.jsonl',
        'reaction_data.jsonl',
    ]

    for filename in files_to_clean:
        filepath = cpt_dir / filename
        if filepath.exists():
            print(f"Cleaning {filename}...")
            stats = clean_jsonl_file(str(filepath))
            all_stats[filename] = stats
            print(f"  Total: {stats['total']}, Cleaned: {stats['cleaned']}")
        else:
            print(f"File not found: {filepath}")

    return all_stats


# ============================================
# MAIN ENTRY POINT
# ============================================

if __name__ == "__main__":
    import sys

    # Default path
    default_dir = Path(__file__).parent.parent.parent.parent / "dataset" / "cpt"

    if len(sys.argv) > 1:
        cpt_dir = sys.argv[1]
    else:
        cpt_dir = str(default_dir)

    print(f"Cleaning CPT files in: {cpt_dir}")
    print("=" * 50)

    stats = clean_all_cpt_files(cpt_dir)

    print("=" * 50)
    print("Cleaning complete!")
    print("\nSummary:")
    for filename, file_stats in stats.items():
        print(f"  {filename}:")
        print(f"    - Total entries: {file_stats['total']}")
        print(f"    - Entries modified: {file_stats['cleaned']}")
