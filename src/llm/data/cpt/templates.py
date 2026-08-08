"""
Templates for CPT (Continued Pre-Training) data generation.

Each template category has multiple variations to increase data diversity.
Templates use placeholders: {name_part}, {formula}, {description}, {pathway_name}, {pathways}
"""

import random


# =============================================================================
# Compound Templates
# =============================================================================

TEMPLATES_COMPOUND = {
    # Templates when formula is available
    "with_formula": [
        "{name_part} has the molecular formula {formula}. {description}",
        "{name_part} is a compound with the formula {formula}. {description}",
        "The compound {name_part} has a molecular formula of {formula}. {description}",
        "The molecular formula of {name_part} is {formula}. {description}",
        "With the molecular formula {formula}, {name_part} is known for the following properties. {description}",
    ],
    # Templates when formula is not available
    "minimal": [
        "{name_part} is a biochemical compound found in metabolic processes. {description}",
        "The compound {name_part} plays a role in biological systems. {description}",
        "This compound is commonly referred to as {name_part}. {description}",
        "{name_part} is a metabolite involved in various biochemical pathways. {description}",
        "As a biochemical compound, {name_part} has been studied extensively. {description}",
    ],
}


# =============================================================================
# Pathway Templates
# =============================================================================

# Templates for standalone pathway samples: {pathway_name}, {description}
TEMPLATES_PATHWAY = [
    "{pathway_name} is a metabolic pathway. {description}",
    "The {pathway_name} pathway is a biochemical process. {description}",
    "{pathway_name} corresponds to a biochemical pathway. {description}",
    "{pathway_name} is a biochemical pathway involved in metabolism. {description}",
    "The metabolic pathway {pathway_name} plays an important role in cellular processes. {description}",
]

# Templates for inserting pathway info into compound samples: {pathways}
TEMPLATES_PATHWAY_INSERTION = [
    "This compound is involved in {pathways} pathways.",
    "It participates in {pathways} pathways.",
    "It plays a role in {pathways} pathways.",
    "This metabolite is part of {pathways} pathways.",
    "It is associated with {pathways} pathways.",
]


# =============================================================================
# Classification Templates
# =============================================================================

# Templates for classification insertion (both levels available)
TEMPLATES_CLASSIFICATION_BOTH = [
    "This compound is classified as {meta_level_1}. Under this class, it is further categorized as {meta_level_2}.",
    "It belongs to the {meta_level_1} class and is specifically categorized as {meta_level_2}.",
    "As a member of the {meta_level_1} category, this compound is further classified as {meta_level_2}.",
    "This metabolite falls under the {meta_level_1} classification, with a more specific category of {meta_level_2}.",
    "Classified as {meta_level_1}, this compound is subcategorized as {meta_level_2}.",
]

# Templates for classification insertion (only level 1 available)
TEMPLATES_CLASSIFICATION_LEVEL1 = [
    "This compound is classified as {meta_level_1}.",
    "It belongs to the {meta_level_1} class.",
    "This metabolite is categorized as {meta_level_1}.",
    "The compound is grouped under {meta_level_1}.",
    "This compound falls under the {meta_level_1} classification.",
]

# Templates for classification insertion (only level 2 available)
TEMPLATES_CLASSIFICATION_LEVEL2 = [
    "This compound belongs to the {meta_level_2} category.",
    "It is classified as {meta_level_2}.",
    "This metabolite is categorized as {meta_level_2}.",
    "This substance is identified as a {meta_level_2}.",
    "This compound falls under the {meta_level_2} classification.",
]


# =============================================================================
# Combined Description Templates
# =============================================================================

# Templates for combining HMDB and PubChem descriptions
TEMPLATES_COMBINE_DESC = [
    "{hmdb_desc} According to other sources, {pubchem_desc}",
    "{hmdb_desc} It is also described as: {pubchem_desc}",
    "{hmdb_desc} Additionally, other sources note that {pubchem_desc}",
]

# Templates for combining SMPDB and KEGG pathway descriptions
TEMPLATES_PATHWAY_COMBINE_DESC = [
    "{smpdb_desc} According to other sources, {kegg_desc}",
    "{smpdb_desc} It is also described as: {kegg_desc}",
    "{smpdb_desc} Additionally, other sources note that {kegg_desc}",
]


# =============================================================================
# Reaction Templates
# =============================================================================

# Templates for standalone reaction samples: {definition}
TEMPLATES_REACTION = [
    "The following reaction occurs in biological systems: {definition}.",
    "A biochemical reaction is defined as: {definition}.",
    "This biochemical reaction is defined as follows: {definition}.",
    "In metabolism, this reaction takes place: {definition}.",
    "The biochemical transformation is described as: {definition}.",
]

# Reaction Classification Templates (both levels available)
TEMPLATES_REACTION_CLASSIFICATION_BOTH = [
    "This reaction is classified as {meta_level_1}. Under this class, it is further categorized as {meta_level_2}.",
    "It belongs to the {meta_level_1} class and is specifically categorized as {meta_level_2}.",
    "As a member of the {meta_level_1} category, this reaction is further classified as {meta_level_2}.",
    "This reaction falls under the {meta_level_1} classification, with a more specific category of {meta_level_2}.",
    "Classified as {meta_level_1}, this reaction is subcategorized as {meta_level_2}.",
]

# Reaction Classification Templates (only level 1 available)
TEMPLATES_REACTION_CLASSIFICATION_LEVEL1 = [
    "This reaction is classified as {meta_level_1}.",
    "It belongs to the {meta_level_1} class.",
    "This reaction is categorized as {meta_level_1}.",
    "The reaction is grouped under {meta_level_1}.",
    "This reaction falls under the {meta_level_1} classification.",
]

# Reaction Classification Templates (only level 2 available)
TEMPLATES_REACTION_CLASSIFICATION_LEVEL2 = [
    "This reaction belongs to the {meta_level_2} category.",
    "It is classified as {meta_level_2}.",
    "This reaction is categorized as {meta_level_2}.",
    "This reaction is identified as a {meta_level_2}.",
    "This reaction falls under the {meta_level_2} classification.",
]


# =============================================================================
# Enzyme Insertion Templates
# =============================================================================

# Templates for inserting enzyme info into reaction samples - NAME + COMMENT available
TEMPLATES_ENZYME_INSERTION_WITH_COMMENT = [
    "This reaction is catalyzed by {enzyme_names}. {enzyme_comments}",
    "The enzyme(s), {enzyme_names}, catalyze this reaction. {enzyme_comments}",
    "{enzyme_names} is responsible for this biochemical transformation. {enzyme_comments}",
    "This reaction is facilitated by {enzyme_names}. {enzyme_comments}",
    "The catalytic activity is performed by {enzyme_names}. {enzyme_comments}",
]

# Templates for inserting enzyme info into reaction samples - NAME only (no COMMENT)
TEMPLATES_ENZYME_INSERTION_NAME_ONLY = [
    "This reaction is catalyzed by {enzyme_names}.",
    "The enzyme(s), {enzyme_names}, catalyze this reaction.",
    "{enzyme_names} is responsible for this biochemical transformation.",
    "This reaction is facilitated by {enzyme_names}.",
    "The catalytic activity is performed by {enzyme_names}.",
]

# Proposition templates for attributing comments to specific enzymes
# Used when there are multiple enzymes with comments
TEMPLATES_ENZYME_COMMENT_ATTRIBUTION = [
    "Regarding {enzyme_name}: {comment}",
    "About {enzyme_name}: {comment}",
    "As for {enzyme_name}: {comment}",
    "Concerning {enzyme_name}: {comment}",
    "{enzyme_name} is characterized as follows: {comment}",
]


# =============================================================================
# Helper Functions
# =============================================================================

def get_compound_template(has_formula: bool) -> str:
    """
    Get a random compound template based on available fields.

    Args:
        has_formula: Whether the compound has a molecular formula.

    Returns:
        A randomly selected template string.
    """
    if has_formula:
        return random.choice(TEMPLATES_COMPOUND["with_formula"])
    else:
        return random.choice(TEMPLATES_COMPOUND["minimal"])


def get_pathway_template() -> str:
    """Get a random pathway template."""
    return random.choice(TEMPLATES_PATHWAY)


def get_pathway_insertion_template() -> str:
    """Get a random pathway insertion template for compound samples."""
    return random.choice(TEMPLATES_PATHWAY_INSERTION)


def get_combine_desc_template() -> str:
    """Get a random template for combining HMDB and PubChem descriptions."""
    return random.choice(TEMPLATES_COMBINE_DESC)


def get_pathway_combine_desc_template() -> str:
    """Get a random template for combining SMPDB and KEGG pathway descriptions."""
    return random.choice(TEMPLATES_PATHWAY_COMBINE_DESC)


def get_classification_template(has_level1: bool, has_level2: bool) -> str:
    """
    Get a random classification insertion template based on available levels.

    Args:
        has_level1: Whether meta_level_1 is available.
        has_level2: Whether meta_level_2 is available.

    Returns:
        A randomly selected template string, or empty string if neither level is available.
    """
    if has_level1 and has_level2:
        return random.choice(TEMPLATES_CLASSIFICATION_BOTH)
    elif has_level1:
        return random.choice(TEMPLATES_CLASSIFICATION_LEVEL1)
    elif has_level2:
        return random.choice(TEMPLATES_CLASSIFICATION_LEVEL2)
    return ""


def get_reaction_template() -> str:
    """Get a random reaction template."""
    return random.choice(TEMPLATES_REACTION)


def get_reaction_classification_template(has_level1: bool, has_level2: bool) -> str:
    """
    Get a random reaction classification insertion template based on available levels.

    Args:
        has_level1: Whether meta_level_1 is available.
        has_level2: Whether meta_level_2 is available.

    Returns:
        A randomly selected template string, or empty string if neither level is available.
    """
    if has_level1 and has_level2:
        return random.choice(TEMPLATES_REACTION_CLASSIFICATION_BOTH)
    elif has_level1:
        return random.choice(TEMPLATES_REACTION_CLASSIFICATION_LEVEL1)
    elif has_level2:
        return random.choice(TEMPLATES_REACTION_CLASSIFICATION_LEVEL2)
    return ""


def get_enzyme_insertion_template(has_comment: bool) -> str:
    """
    Get a random enzyme insertion template based on comment availability.

    Args:
        has_comment: Whether any enzyme has a comment available.

    Returns:
        A randomly selected template string.
    """
    if has_comment:
        return random.choice(TEMPLATES_ENZYME_INSERTION_WITH_COMMENT)
    else:
        return random.choice(TEMPLATES_ENZYME_INSERTION_NAME_ONLY)


def get_enzyme_comment_attribution_template() -> str:
    """Get a random template for attributing a comment to a specific enzyme."""
    return random.choice(TEMPLATES_ENZYME_COMMENT_ATTRIBUTION)
