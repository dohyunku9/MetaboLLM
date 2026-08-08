"""
Create continued pretraining (CPT) data for Qwen model domain adaptation.

Generates natural language text combining compound metadata with descriptions.
- Compound samples: name + formula + description + pathway names
- Pathway samples: pathway name + description (no metabolite list)

Output format: plain text suitable for continued pretraining.

Usage:
    python src/llm/data/cpt/create_cpt_data.py
"""

import json
import os
import numpy as np
import pandas as pd
import random
from pathlib import Path
from tqdm import tqdm

from dotenv import load_dotenv

from llm.data.shared_utils import (
    get_text_content,
    flatten_ids,
    get_all_names,
    format_list_naturally,
)

from llm.data.cpt.templates import (
    get_compound_template,
    get_pathway_template,
    get_pathway_insertion_template,
    get_combine_desc_template,
    get_pathway_combine_desc_template,
    get_classification_template,
    get_reaction_template,
    get_reaction_classification_template,
    get_enzyme_insertion_template,
    get_enzyme_comment_attribution_template,
)
from llm.data.cpt.clean_cpt_data import clean_cpt_text

# =============================================================================
# Load environment variables
# =============================================================================
load_dotenv()

# =============================================================================
# Path Configuration (from .env)
# =============================================================================
COMPOUNDS_FILE = Path(os.getenv(
    "COMPOUNDS_FILE",
    "data/metabolite_db/combined_compounds.parquet"
))
PATHWAYS_FILE = Path(os.getenv(
    "PATHWAYS_FILE",
    "data/metabolite_db/combined_pathways.parquet"
))
OUTPUT_DIR = Path(os.getenv(
    "CPT_DATA_DIR",
    "data/llm/cpt"
))
REACTIONS_FILE = Path(os.getenv(
    "REACTIONS_FILE",
    "data/metabolite_db/combined_reactions.parquet"
))
ENZYMES_FILE = Path(os.getenv(
    "ENZYMES_FILE",
    "data/metabolite_db/combined_enzymes.parquet"
))

# Compound sample config
MAX_PATHWAYS_PER_COMPOUND = 8  # Max pathways to include per compound

# Reaction sample config
MAX_ENZYMES_PER_REACTION = 5  # Max enzymes to include per reaction


def get_classification_levels(row) -> tuple:
    """Get classification levels (meta_level_1, meta_level_2) for a compound."""
    level1 = get_text_content(row.get('meta_level_1', ''))
    level2 = get_text_content(row.get('meta_level_2', ''))
    return level1, level2


def build_name_phrase(names: list) -> str:
    """
    Build a natural name phrase from list of names.

    Examples:
        ["Glucose"] -> "Glucose"
        ["Glycyltyrosine", "Glycyl-L-tyrosine"] -> "Glycyltyrosine, also known as Glycyl-L-tyrosine,"
        ["Glucose", "D-Glucose", "Dextrose"] -> "Glucose, also known as D-Glucose and Dextrose,"
    """
    if not names:
        return ""

    primary = names[0]

    # Filter alternative names: skip if same as primary (case-insensitive)
    alt_names = []
    for name in names[1:]:
        if name.lower() != primary.lower():
            alt_names.append(name)

    if not alt_names:
        return primary
    elif len(alt_names) == 1:
        return f"{primary}, also known as {alt_names[0]},"
    else:
        # Join with commas and 'and' for the last one
        alt_str = ", ".join(alt_names[:-1]) + " and " + alt_names[-1]
        return f"{primary}, also known as {alt_str},"


def create_sample(names: list, formula: str, description: str) -> str:
    """Create a single pretraining sample."""
    has_formula = len(formula) > 0
    template = get_compound_template(has_formula)
    name_part = build_name_phrase(names)

    # Fill in the template
    text = template.format(
        name_part=name_part,
        formula=formula if has_formula else "",
        description=description
    )

    return text


def build_compound_to_pathways(df_pathways: pd.DataFrame) -> dict:
    """Build mapping from compound IDs (kegg_id, hmdb_id) to pathway names."""
    compound_id_to_pathways = {}

    for _, row in df_pathways.iterrows():
        pathway_name = get_text_content(row.get('name', ''))
        if not pathway_name:
            continue

        # Map all kegg_ids to this pathway
        for kid in flatten_ids(row.get('kegg_id')):
            if kid not in compound_id_to_pathways:
                compound_id_to_pathways[kid] = set()
            compound_id_to_pathways[kid].add(pathway_name)

        # Map all hmdb_ids to this pathway
        for hid in flatten_ids(row.get('hmdb_id')):
            if hid not in compound_id_to_pathways:
                compound_id_to_pathways[hid] = set()
            compound_id_to_pathways[hid].add(pathway_name)

    return compound_id_to_pathways


def get_pathways_for_compound(row, compound_to_pathways: dict) -> list:
    """Get pathway names for a compound row."""
    pathway_names = set()

    for kid in flatten_ids(row.get('kegg_id')):
        if kid in compound_to_pathways:
            pathway_names.update(compound_to_pathways[kid])

    for hid in flatten_ids(row.get('hmdb_id')):
        if hid in compound_to_pathways:
            pathway_names.update(compound_to_pathways[hid])

    return list(pathway_names)


def select_pathways(names: list, max_count: int = MAX_PATHWAYS_PER_COMPOUND) -> list:
    """
    Select pathways for compound sample.

    If <= max_count: return all
    If > max_count: return random selection up to max_count
    """
    if len(names) <= max_count:
        return names

    return random.sample(names, max_count)


def process_pathways(df_pathways: pd.DataFrame) -> tuple:
    """Process pathways and generate pretraining samples."""
    samples = []
    stats = {
        "total_pathways": len(df_pathways),
        "smpdb_samples": 0,
        "kegg_samples": 0,
        "combined_samples": 0,
        "skipped_no_name": 0,
        "skipped_no_desc": 0,
    }

    for _, row in tqdm(df_pathways.iterrows(), total=len(df_pathways), desc="Processing pathways"):
        pathway_name = get_text_content(row.get('name', ''))
        if not pathway_name:
            stats["skipped_no_name"] += 1
            continue

        # Get descriptions from both sources
        smpdb_desc = get_text_content(row.get('smpdb_description', ''))
        kegg_desc = get_text_content(row.get('kegg_description', ''))

        # Process based on available descriptions
        if smpdb_desc and kegg_desc:
            # Both descriptions available - combine them (SMPDB first, then KEGG)
            combined_desc = get_pathway_combine_desc_template().format(
                smpdb_desc=smpdb_desc, kegg_desc=kegg_desc
            )
            template = get_pathway_template()
            text = template.format(
                pathway_name=pathway_name,
                description=combined_desc
            )
            # Apply cleaning (removes references, placeholders)
            text = clean_cpt_text(text, entry_type="pathway")
            samples.append({"text": text, "type": "pathway", "source": "pathway_combined"})
            stats["combined_samples"] += 1
        elif smpdb_desc:
            # Only SMPDB description
            template = get_pathway_template()
            text = template.format(
                pathway_name=pathway_name,
                description=smpdb_desc
            )
            # Apply cleaning (removes references, placeholders)
            text = clean_cpt_text(text, entry_type="pathway")
            samples.append({"text": text, "type": "pathway", "source": "pathway_smpdb"})
            stats["smpdb_samples"] += 1
        elif kegg_desc:
            # Only KEGG description
            template = get_pathway_template()
            text = template.format(
                pathway_name=pathway_name,
                description=kegg_desc
            )
            # Apply cleaning (removes references, placeholders)
            text = clean_cpt_text(text, entry_type="pathway")
            samples.append({"text": text, "type": "pathway", "source": "pathway_kegg"})
            stats["kegg_samples"] += 1
        else:
            # No description available
            stats["skipped_no_desc"] += 1

    return samples, stats


def process_compounds(df: pd.DataFrame, compound_to_pathways: dict) -> tuple:
    """Process compounds and generate pretraining samples."""
    samples = []
    stats = {
        "total_rows": len(df),
        "hmdb_samples": 0,
        "pubchem_samples": 0,
        "combined_samples": 0,
        "skipped_no_name": 0,
        "skipped_no_desc": 0,
        "template_distribution": {"with_formula": 0, "minimal": 0},
        "name_counts": {1: 0, 2: 0, 3: 0},  # Track how many names per sample
        "with_pathways": 0,
        "without_pathways": 0,
        "pathway_counts": [],  # Track pathway counts per compound
        "classification_both": 0,
        "classification_level1_only": 0,
        "classification_level2_only": 0,
        "classification_none": 0,
    }

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing compounds"):
        names = get_all_names(row)
        if not names:
            stats["skipped_no_name"] += 1
            continue

        formula = get_text_content(row.get('formula', ''))

        # Get pathways for this compound
        pathways = get_pathways_for_compound(row, compound_to_pathways)
        selected_pathways = select_pathways(pathways)
        pathway_str = ""
        if selected_pathways:
            pathway_template = get_pathway_insertion_template()
            pathway_str = " " + pathway_template.format(
                pathways=format_list_naturally(selected_pathways)
            )
            stats["with_pathways"] += 1
            stats["pathway_counts"].append(len(selected_pathways))
        else:
            stats["without_pathways"] += 1

        # Get classification levels
        level1, level2 = get_classification_levels(row)
        classification_str = ""
        if level1 and level2:
            classification_template = get_classification_template(True, True)
            classification_str = " " + classification_template.format(
                meta_level_1=level1, meta_level_2=level2
            )
            stats["classification_both"] += 1
        elif level1:
            classification_template = get_classification_template(True, False)
            classification_str = " " + classification_template.format(meta_level_1=level1)
            stats["classification_level1_only"] += 1
        elif level2:
            classification_template = get_classification_template(False, True)
            classification_str = " " + classification_template.format(meta_level_2=level2)
            stats["classification_level2_only"] += 1
        else:
            stats["classification_none"] += 1

        # Track template type for stats
        has_formula = len(formula) > 0
        template_type = "with_formula" if has_formula else "minimal"

        # Get descriptions
        hmdb_desc = get_text_content(row.get('hmdb_description', ''))
        pubchem_desc = get_text_content(row.get('pubchem_description', ''))

        # Process based on available descriptions
        if hmdb_desc and pubchem_desc:
            # Both descriptions available - combine them
            combined_desc = get_combine_desc_template().format(
                hmdb_desc=hmdb_desc, pubchem_desc=pubchem_desc
            )
            sample = create_sample(names, formula, combined_desc)
            sample += classification_str  # Add classification BEFORE pathways
            sample += pathway_str
            # Apply cleaning (removes boilerplate, references, placeholders)
            sample = clean_cpt_text(sample, entry_type="compound")
            samples.append({"text": sample, "type": "compound", "source": "combined"})
            stats["combined_samples"] += 1
            stats["template_distribution"][template_type] += 1
            stats["name_counts"][min(len(names), 3)] += 1
        elif hmdb_desc:
            # Only HMDB description
            sample = create_sample(names, formula, hmdb_desc)
            sample += classification_str  # Add classification BEFORE pathways
            sample += pathway_str
            # Apply cleaning (removes boilerplate, references, placeholders)
            sample = clean_cpt_text(sample, entry_type="compound")
            samples.append({"text": sample, "type": "compound", "source": "hmdb"})
            stats["hmdb_samples"] += 1
            stats["template_distribution"][template_type] += 1
            stats["name_counts"][min(len(names), 3)] += 1
        elif pubchem_desc:
            # Only PubChem description
            sample = create_sample(names, formula, pubchem_desc)
            sample += classification_str  # Add classification BEFORE pathways
            sample += pathway_str
            # Apply cleaning (removes boilerplate, references, placeholders)
            sample = clean_cpt_text(sample, entry_type="compound")
            samples.append({"text": sample, "type": "compound", "source": "pubchem"})
            stats["pubchem_samples"] += 1
            stats["template_distribution"][template_type] += 1
            stats["name_counts"][min(len(names), 3)] += 1
        else:
            # No description available
            stats["skipped_no_desc"] += 1

    return samples, stats


# =============================================================================
# Reaction Processing Functions
# =============================================================================

def build_enzyme_lookup(df_enzymes: pd.DataFrame) -> dict:
    """Build mapping from enzyme ID (EC number) to {name, comment}."""
    enzyme_lookup = {}

    for ec_number, row in df_enzymes.iterrows():
        ec_str = str(ec_number).strip()
        if not ec_str:
            continue

        name = get_text_content(row.get('NAME', ''))
        comment = get_text_content(row.get('COMMENT', ''))

        enzyme_lookup[ec_str] = {
            "name": name,
            "comment": comment,
        }

    return enzyme_lookup


def parse_enzyme_ids(enzyme_val) -> list:
    """Parse enzyme IDs from the ENZYME column (handles list format like [3.6.1.10])."""
    if enzyme_val is None or (isinstance(enzyme_val, float) and np.isnan(enzyme_val)):
        return []

    if isinstance(enzyme_val, str):
        # Handle string format like "[3.6.1.10]" or "3.6.1.10"
        enzyme_val = enzyme_val.strip()
        if not enzyme_val or enzyme_val.lower() == 'none':
            return []
        # Remove brackets if present
        enzyme_val = enzyme_val.strip('[]')
        # Split by comma if multiple
        return [e.strip() for e in enzyme_val.split(',') if e.strip()]

    if isinstance(enzyme_val, (list, np.ndarray)):
        return [str(e).strip() for e in enzyme_val if e is not None and str(e).strip()]

    return []


def get_enzymes_for_reaction(enzyme_ids: list, enzyme_lookup: dict) -> list:
    """Look up enzyme details for given EC numbers."""
    enzymes = []
    for ec_id in enzyme_ids:
        if ec_id in enzyme_lookup:
            enzymes.append(enzyme_lookup[ec_id])
    return enzymes


def select_enzymes(enzymes: list, max_count: int = MAX_ENZYMES_PER_REACTION) -> list:
    """Select enzymes for reaction sample, limiting to max_count."""
    if len(enzymes) <= max_count:
        return enzymes
    return random.sample(enzymes, max_count)


def get_primary_enzyme_name(name: str) -> str:
    """
    Get the primary enzyme name by splitting on ';' and taking the first one.

    Example: "endopolyphosphatase; polyphosphate depolymerase" -> "endopolyphosphatase"
    """
    if not name:
        return ""
    # Split by ';' and take the first name
    primary = name.split(';')[0].strip()
    return primary


def format_enzyme_names(enzymes: list) -> str:
    """Format enzyme NAMEs naturally (e.g., 'enzyme A, enzyme B, and enzyme C')."""
    names = [get_primary_enzyme_name(e["name"]) for e in enzymes if e["name"]]
    return format_list_naturally(names)


def format_enzyme_comments(enzymes: list) -> str:
    """
    Format enzyme COMMENTs with attribution (Option C).

    For each enzyme with a comment, uses a random attribution template.
    Example output: "Regarding enzyme A: [comment A]. About enzyme B: [comment B]."
    """
    attributed_comments = []
    for e in enzymes:
        if e["comment"]:
            enzyme_name = get_primary_enzyme_name(e["name"])
            if enzyme_name:
                template = get_enzyme_comment_attribution_template()
                attributed = template.format(
                    enzyme_name=enzyme_name,
                    comment=e["comment"]
                )
                attributed_comments.append(attributed)

    if not attributed_comments:
        return ""
    return " ".join(attributed_comments)


def get_reaction_classification_levels(row) -> tuple:
    """Get classification levels (level_1, level_2) for a reaction."""
    level1 = get_text_content(row.get('level_1', ''))
    level2 = get_text_content(row.get('level_2', ''))
    return level1, level2


def process_reactions(df_reactions: pd.DataFrame, enzyme_lookup: dict) -> tuple:
    """Process reactions and generate pretraining samples."""
    samples = []
    stats = {
        "total_reactions": len(df_reactions),
        "reaction_samples": 0,
        "skipped_no_definition": 0,
        "with_enzymes": 0,
        "without_enzymes": 0,
        "enzyme_counts": [],
        "with_enzyme_comments": 0,
        "without_enzyme_comments": 0,
        "classification_both": 0,
        "classification_level1_only": 0,
        "classification_level2_only": 0,
        "classification_none": 0,
    }

    for _, row in tqdm(df_reactions.iterrows(), total=len(df_reactions), desc="Processing reactions"):
        # Get reaction definition
        definition = get_text_content(row.get('DEFINITION', ''))
        if not definition:
            stats["skipped_no_definition"] += 1
            continue

        # Create base reaction text from template
        template = get_reaction_template()
        text = template.format(definition=definition)

        # Get classification levels
        level1, level2 = get_reaction_classification_levels(row)
        classification_str = ""
        if level1 and level2:
            classification_template = get_reaction_classification_template(True, True)
            classification_str = " " + classification_template.format(
                meta_level_1=level1, meta_level_2=level2
            )
            stats["classification_both"] += 1
        elif level1:
            classification_template = get_reaction_classification_template(True, False)
            classification_str = " " + classification_template.format(meta_level_1=level1)
            stats["classification_level1_only"] += 1
        elif level2:
            classification_template = get_reaction_classification_template(False, True)
            classification_str = " " + classification_template.format(meta_level_2=level2)
            stats["classification_level2_only"] += 1
        else:
            stats["classification_none"] += 1

        text += classification_str

        # Get enzymes for this reaction
        enzyme_ids = parse_enzyme_ids(row.get('ENZYME', ''))
        enzymes = get_enzymes_for_reaction(enzyme_ids, enzyme_lookup)
        selected_enzymes = select_enzymes(enzymes)

        if selected_enzymes:
            enzyme_names = format_enzyme_names(selected_enzymes)
            enzyme_comments = format_enzyme_comments(selected_enzymes)

            if enzyme_names:  # Only add if we have enzyme names
                has_comment = bool(enzyme_comments)
                enzyme_template = get_enzyme_insertion_template(has_comment)

                if has_comment:
                    enzyme_str = " " + enzyme_template.format(
                        enzyme_names=enzyme_names,
                        enzyme_comments=enzyme_comments
                    )
                    stats["with_enzyme_comments"] += 1
                else:
                    enzyme_str = " " + enzyme_template.format(enzyme_names=enzyme_names)
                    stats["without_enzyme_comments"] += 1

                text += enzyme_str
                stats["with_enzymes"] += 1
                stats["enzyme_counts"].append(len(selected_enzymes))
            else:
                stats["without_enzymes"] += 1
        else:
            stats["without_enzymes"] += 1

        # Apply cleaning (removes references, placeholders)
        text = clean_cpt_text(text, entry_type="reaction")

        samples.append({"text": text, "type": "reaction", "source": "reaction"})
        stats["reaction_samples"] += 1

    return samples, stats


def main():
    from datetime import datetime

    random.seed(42)

    # Load data
    df_compounds = pd.read_parquet(COMPOUNDS_FILE)
    df_pathways = pd.read_parquet(PATHWAYS_FILE)
    df_reactions = pd.read_parquet(REACTIONS_FILE)
    df_enzymes = pd.read_parquet(ENZYMES_FILE)

    # Build compound ID to pathway mapping (uses full df_pathways for compound-pathway links)
    compound_to_pathways = build_compound_to_pathways(df_pathways)

    # Build enzyme lookup
    enzyme_lookup = build_enzyme_lookup(df_enzymes)

    # Process compounds, pathways, and reactions
    compound_samples, compound_stats = process_compounds(df_compounds, compound_to_pathways)
    pathway_samples, pathway_stats = process_pathways(df_pathways)
    reaction_samples, reaction_stats = process_reactions(df_reactions, enzyme_lookup)

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save compound data
    compound_file = OUTPUT_DIR / "compound_data.jsonl"
    with open(compound_file, "w", encoding="utf-8") as f:
        for sample in compound_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    # Save pathway data
    pathway_file = OUTPUT_DIR / "pathway_data.jsonl"
    with open(pathway_file, "w", encoding="utf-8") as f:
        for sample in pathway_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    # Save reaction data
    reaction_file = OUTPUT_DIR / "reaction_data.jsonl"
    with open(reaction_file, "w", encoding="utf-8") as f:
        for sample in reaction_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    # Combine for statistics
    all_samples = compound_samples + pathway_samples + reaction_samples

    # Build summary
    lines = []
    lines.append("=" * 70)
    lines.append("CPT DATA GENERATION SUMMARY")
    lines.append("=" * 70)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Compound output: {compound_file}")
    lines.append(f"Pathway output: {pathway_file}")
    lines.append(f"Reaction output: {reaction_file}")
    lines.append("")

    lines.append("=" * 50)
    lines.append("INPUT DATA")
    lines.append("=" * 50)
    lines.append(f"Compounds: {len(df_compounds):,}")
    lines.append(f"Pathways: {len(df_pathways):,}")
    lines.append(f"Reactions: {len(df_reactions):,}")
    lines.append(f"Enzymes: {len(df_enzymes):,}")
    lines.append(f"Compound IDs mapped to pathways: {len(compound_to_pathways):,}")
    lines.append(f"Enzyme IDs in lookup: {len(enzyme_lookup):,}")

    lines.append("")
    lines.append("=" * 50)
    lines.append("COMPOUND STATISTICS")
    lines.append("=" * 50)
    lines.append(f"Total compounds: {compound_stats['total_rows']:,}")
    lines.append(f"HMDB only samples: {compound_stats['hmdb_samples']:,}")
    lines.append(f"PubChem only samples: {compound_stats['pubchem_samples']:,}")
    lines.append(f"Combined (HMDB+PubChem) samples: {compound_stats['combined_samples']:,}")
    lines.append(f"Total compound samples: {len(compound_samples):,}")
    lines.append(f"Skipped (no name): {compound_stats['skipped_no_name']:,}")
    lines.append(f"Skipped (no desc): {compound_stats['skipped_no_desc']:,}")
    lines.append("")
    lines.append("Template distribution:")
    for t_type, count in compound_stats["template_distribution"].items():
        lines.append(f"  {t_type}: {count:,}")
    lines.append("")
    lines.append("Name count distribution:")
    for n_count, count in compound_stats["name_counts"].items():
        label = f"{n_count} name(s)" if n_count < 3 else "3+ names"
        lines.append(f"  {label}: {count:,}")
    lines.append("")
    lines.append("Pathway inclusion:")
    lines.append(f"  With pathways: {compound_stats['with_pathways']:,}")
    lines.append(f"  Without pathways: {compound_stats['without_pathways']:,}")
    if compound_stats["pathway_counts"]:
        counts = compound_stats["pathway_counts"]
        lines.append("")
        lines.append("Pathways per compound (when present):")
        lines.append(f"  Min: {min(counts)}")
        lines.append(f"  Max: {max(counts)}")
        lines.append(f"  Mean: {sum(counts)/len(counts):.1f}")
    lines.append("")
    lines.append("Classification inclusion:")
    lines.append(f"  Both levels: {compound_stats['classification_both']:,}")
    lines.append(f"  Level 1 only: {compound_stats['classification_level1_only']:,}")
    lines.append(f"  Level 2 only: {compound_stats['classification_level2_only']:,}")
    lines.append(f"  No classification: {compound_stats['classification_none']:,}")

    lines.append("")
    lines.append("=" * 50)
    lines.append("PATHWAY STATISTICS")
    lines.append("=" * 50)
    lines.append(f"Total pathways: {pathway_stats['total_pathways']:,}")
    lines.append(f"SMPDB only samples: {pathway_stats['smpdb_samples']:,}")
    lines.append(f"KEGG only samples: {pathway_stats['kegg_samples']:,}")
    lines.append(f"Combined (SMPDB+KEGG) samples: {pathway_stats['combined_samples']:,}")
    lines.append(f"Total pathway samples: {len(pathway_samples):,}")
    lines.append(f"Skipped (no name): {pathway_stats['skipped_no_name']:,}")
    lines.append(f"Skipped (no description): {pathway_stats['skipped_no_desc']:,}")

    lines.append("")
    lines.append("=" * 50)
    lines.append("REACTION STATISTICS")
    lines.append("=" * 50)
    lines.append(f"Total reactions: {reaction_stats['total_reactions']:,}")
    lines.append(f"Reaction samples: {reaction_stats['reaction_samples']:,}")
    lines.append(f"Skipped (no definition): {reaction_stats['skipped_no_definition']:,}")
    lines.append("")
    lines.append("Enzyme inclusion:")
    lines.append(f"  With enzymes: {reaction_stats['with_enzymes']:,}")
    lines.append(f"  Without enzymes: {reaction_stats['without_enzymes']:,}")
    if reaction_stats["enzyme_counts"]:
        counts = reaction_stats["enzyme_counts"]
        lines.append("")
        lines.append("Enzymes per reaction (when present):")
        lines.append(f"  Min: {min(counts)}")
        lines.append(f"  Max: {max(counts)}")
        lines.append(f"  Mean: {sum(counts)/len(counts):.1f}")
    lines.append("")
    lines.append("Enzyme comment inclusion:")
    lines.append(f"  With comments: {reaction_stats['with_enzyme_comments']:,}")
    lines.append(f"  Without comments: {reaction_stats['without_enzyme_comments']:,}")
    lines.append("")
    lines.append("Classification inclusion:")
    lines.append(f"  Both levels: {reaction_stats['classification_both']:,}")
    lines.append(f"  Level 1 only: {reaction_stats['classification_level1_only']:,}")
    lines.append(f"  Level 2 only: {reaction_stats['classification_level2_only']:,}")
    lines.append(f"  No classification: {reaction_stats['classification_none']:,}")

    lines.append("")
    lines.append("=" * 50)
    lines.append("COMBINED STATISTICS")
    lines.append("=" * 50)
    lines.append(f"Total samples: {len(all_samples):,}")
    lengths = [len(s["text"]) for s in all_samples]
    lines.append("")
    lines.append("Text length statistics (characters):")
    lines.append(f"  Min: {min(lengths):,}")
    lines.append(f"  Max: {max(lengths):,}")
    lines.append(f"  Mean: {sum(lengths)/len(lengths):,.0f}")
    lines.append(f"  Median: {sorted(lengths)[len(lengths)//2]:,}")

    lines.append("")
    lines.append("=" * 50)
    lines.append("SAMPLE EXAMPLES")
    lines.append("=" * 50)

    random.seed(42)
    for source in ["hmdb", "pubchem", "combined", "pathway_smpdb", "pathway_kegg", "pathway_combined", "reaction"]:
        source_samples = [s for s in all_samples if s["source"] == source]
        if source_samples:
            example = random.choice(source_samples)
            lines.append(f"\n--- {source.upper()} Example ---")
            text = example['text'][:600] + "..." if len(example['text']) > 600 else example['text']
            lines.append(text)

    # Save summary
    summary_file = OUTPUT_DIR / "summary.txt"
    with open(summary_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
