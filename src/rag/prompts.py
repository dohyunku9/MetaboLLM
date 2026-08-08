"""
Prompt templates for metabolite inference.

This module contains all prompt templates used in run_describe_metabolites.py.
Returns messages list for use with tokenizer.apply_chat_template().

Supports template variants for training data diversity:
- base (default): Standard template for inference
- v1: System prompt variation
- v2: Task intro variation
"""

from typing import Dict, List, Optional

from langsmith import traceable


# =============================================================================
# System Prompts - Base
# =============================================================================

SYSTEM_PROMPT_RAG_BASE = """You are a biomedical expert in metabolomics and biochemical pathways.
Base your reasoning on the provided contexts and integrate general biochemical knowledge.""".strip()

SYSTEM_PROMPT_NO_RAG_BASE = """You are a biomedical expert in metabolomics and biochemical pathways.
Draw on your biochemical knowledge to describe the input metabolite.""".strip()


# =============================================================================
# System Prompts - Variants
# =============================================================================

SYSTEM_PROMPT_RAG_V1 = """As a specialist in metabolomics and biochemical pathways, analyze the input metabolite.
Ground your reasoning in the provided contexts while integrating biochemical knowledge.""".strip()

SYSTEM_PROMPT_NO_RAG_V1 = """As a specialist in metabolomics and biochemical pathways, analyze the input metabolite.
Use your biochemical knowledge to support your description.""".strip()

SYSTEM_PROMPT_RAG_V2 = """You have expertise in biochemical pathways and metabolomics.
Reason from the provided evidence and integrate general biochemical knowledge.""".strip()

SYSTEM_PROMPT_NO_RAG_V2 = """You have expertise in biochemical pathways and metabolomics.
Describe the metabolite based on your biochemical knowledge.""".strip()


# =============================================================================
# Task Templates - RAG
# =============================================================================

TASK_RAG_BASE = """## Task
Write a 300-350 word description covering:
1. The biological role and functional significance of the input metabolite
2. Its connections to other metabolites through the provided reactions and pathways
3. Its overall significance in cellular metabolism"""

TASK_RAG_V1 = """## Task
Provide a comprehensive description (300-350 words) addressing:
1. The biological role and functional significance of the input metabolite
2. Its connections to other metabolites through the provided reactions and pathways
3. Its overall significance in cellular metabolism"""

TASK_RAG_V2 = """## Task
Compose a description of approximately 300-350 words that covers:
1. The biological role and functional significance of the input metabolite
2. Its connections to other metabolites through the provided reactions and pathways
3. Its overall significance in cellular metabolism"""


# =============================================================================
# Task Templates - No-RAG
# =============================================================================

TASK_NO_RAG_BASE = """## Task
Write a 300-350 word description covering:
1. The biological role and functional significance of the input metabolite
2. Its biochemical properties and known functions
3. Its overall significance in cellular metabolism"""

TASK_NO_RAG_V1 = """## Task
Provide a comprehensive description (300-350 words) addressing:
1. The biological role and functional significance of the input metabolite
2. Its biochemical properties and known functions
3. Its overall significance in cellular metabolism"""

TASK_NO_RAG_V2 = """## Task
Compose a description of approximately 300-350 words that covers:
1. The biological role and functional significance of the input metabolite
2. Its biochemical properties and known functions
3. Its overall significance in cellular metabolism"""


# =============================================================================
# Output Format Templates
# =============================================================================

OUTPUT_FORMAT_RAG = """## Output Format
- Begin directly with content (no preamble)
- Write as flowing paragraphs, no bullet points or headers
- Integrate across contexts rather than summarizing each separately
- Explain *why* relationships exist, not just *that* they exist"""

OUTPUT_FORMAT_NO_RAG = """## Output Format
- Begin directly with content (no preamble)
- Write as flowing paragraphs, no bullet points or headers
- Explain the underlying biochemical mechanisms"""


# =============================================================================
# Context Section Descriptions
# =============================================================================

REACTION_DESCRIPTION = "Metabolites that directly interact with the input in biochemical reactions."
PATHWAY_DESCRIPTION = "Pathways providing broader biological context for the input."


# =============================================================================
# Variant Mappings
# =============================================================================

SYSTEM_PROMPTS_RAG = {
    "base": SYSTEM_PROMPT_RAG_BASE,
    "v1": SYSTEM_PROMPT_RAG_V1,
    "v2": SYSTEM_PROMPT_RAG_V2,
}

SYSTEM_PROMPTS_NO_RAG = {
    "base": SYSTEM_PROMPT_NO_RAG_BASE,
    "v1": SYSTEM_PROMPT_NO_RAG_V1,
    "v2": SYSTEM_PROMPT_NO_RAG_V2,
}

TASK_TEMPLATES_RAG = {
    "base": TASK_RAG_BASE,
    "v1": TASK_RAG_V1,
    "v2": TASK_RAG_V2,
}

TASK_TEMPLATES_NO_RAG = {
    "base": TASK_NO_RAG_BASE,
    "v1": TASK_NO_RAG_V1,
    "v2": TASK_NO_RAG_V2,
}


# =============================================================================
# Metabolite Text Formatting
# =============================================================================

def _parse_metabolite_text(text: str) -> dict:
    """
    Parse Qdrant metabolite text into structured components.

    Returns:
        {
            'kegg_names': ['name1', 'name2'],
            'hmdb_names': ['name'],
            'pubchem_names': ['name'],
            'hmdb_description': 'desc' or None,
            'pubchem_description': 'desc' or None,
        }
    """
    lines = text.strip().split('\n')
    result = {
        'kegg_names': [],
        'hmdb_names': [],
        'pubchem_names': [],
        'hmdb_description': None,
        'pubchem_description': None,
    }

    for line in lines:
        line = line.strip()
        if not line:
            continue

        if line.startswith('KEGG Name:'):
            names = line[len('KEGG Name:'):].strip()
            result['kegg_names'] = [n.strip() for n in names.split(';') if n.strip()]
        elif line.startswith('HMDB Name:'):
            name = line[len('HMDB Name:'):].strip()
            if name:
                result['hmdb_names'].append(name)
        elif line.startswith('PubChem Name:'):
            name = line[len('PubChem Name:'):].strip()
            if name:
                result['pubchem_names'].append(name)
        elif line.startswith('HMDB Description:'):
            desc = line[len('HMDB Description:'):].strip()
            if desc:
                result['hmdb_description'] = desc
        elif line.startswith('PubChem Description:'):
            desc = line[len('PubChem Description:'):].strip()
            if desc:
                result['pubchem_description'] = desc

    return result


def _format_metabolite_text(text: str, max_names: int = 5) -> str:
    """
    Reformat metabolite text with deduplicated names.

    Args:
        text: Original Qdrant metabolite text
        max_names: Maximum number of names to include (default 5)

    Returns:
        Reformatted text with "Names: ..." and "Description: ..."
    """
    parsed = _parse_metabolite_text(text)

    # Collect all unique names (preserve order, deduplicate, case-insensitive)
    seen = set()
    unique_names = []
    for name in (parsed['kegg_names'] + parsed['hmdb_names'] + parsed['pubchem_names']):
        name_lower = name.lower()
        if name_lower not in seen:
            seen.add(name_lower)
            unique_names.append(name)

    # Limit number of names
    if len(unique_names) > max_names:
        unique_names = unique_names[:max_names]

    # Build output
    parts = []
    if unique_names:
        parts.append(f"Names: {', '.join(unique_names)}")

    # Use HMDB description preferentially, fallback to PubChem
    description = parsed['hmdb_description'] or parsed['pubchem_description']
    if description:
        parts.append(f"Description: {description}")

    return '\n'.join(parts)


# =============================================================================
# User Content Builders
# =============================================================================

def _build_rag_user_content(
    input_metabolite: Dict,
    reaction_metabolites: List[Dict],
    pathway_metabolites: List[Dict],
    variant: str = "base",
) -> str:
    """Build the user content with RAG context."""
    parts = []

    # Task first (so model knows the goal while reading context)
    task_template = TASK_TEMPLATES_RAG.get(variant, TASK_RAG_BASE)
    parts.append(task_template)

    # Input metabolite
    parts.append("## Input Metabolite")
    parts.append(_format_metabolite_text(input_metabolite['text']))

    # Reaction metabolites
    if reaction_metabolites:
        parts.append(f"## Reactions (n={len(reaction_metabolites)})")
        parts.append(REACTION_DESCRIPTION)

        for i, met_data in enumerate(reaction_metabolites, 1):
            parts.append(f"### Related Metabolite {i}")
            parts.append(_format_metabolite_text(met_data['metabolite_text']))
            if met_data.get('reaction_texts'):
                parts.append("**Reaction(s) linking to input:**")
                for reaction_text in met_data['reaction_texts']:
                    parts.append(f"- {reaction_text}")

    # Pathway metabolites
    if pathway_metabolites:
        total_metabolites = sum(len(p.get('metabolites', [])) for p in pathway_metabolites)
        parts.append(f"## Pathways ({len(pathway_metabolites)} pathways, {total_metabolites} metabolites)")
        parts.append(PATHWAY_DESCRIPTION)

        for i, pathway_data in enumerate(pathway_metabolites, 1):
            parts.append(f"### Pathway {i}")
            parts.append(pathway_data['pathway_text'])

            metabolites = pathway_data.get('metabolites', [])
            if metabolites:
                parts.append("**Similar metabolites in this pathway:**")
                for met in metabolites:
                    parts.append(f"- {_format_metabolite_text(met['text'])}")

    # Output format at the end (closer to generation, better adherence)
    parts.append(OUTPUT_FORMAT_RAG)

    return "\n\n".join(parts)


def _build_no_rag_user_content(
    input_metabolite: Dict,
    variant: str = "base",
) -> str:
    """Build the user content WITHOUT RAG context."""
    parts = []

    # Task first (so model knows the goal)
    task_template = TASK_TEMPLATES_NO_RAG.get(variant, TASK_NO_RAG_BASE)
    parts.append(task_template)

    # Input metabolite
    parts.append("## Input Metabolite")
    parts.append(_format_metabolite_text(input_metabolite['text']))

    # Output format at the end
    parts.append(OUTPUT_FORMAT_NO_RAG)

    return "\n\n".join(parts)


# =============================================================================
# Prompt Builders - Return messages list for chat template
# =============================================================================

@traceable(name="build_rag_prompt", run_type="chain")
def build_rag_prompt(
    input_metabolite: Dict,
    reaction_metabolites: List[Dict],
    pathway_metabolites: List[Dict],
    variant: str = "base",
) -> List[Dict[str, str]]:
    """
    Build the prompt with RAG context.

    Args:
        input_metabolite: Input metabolite dict with 'text' key
        reaction_metabolites: List of reaction-linked metabolite dicts
        pathway_metabolites: List of pathway-linked metabolite dicts
        variant: Template variant ("base", "v1", "v2") for training diversity

    Returns:
        List of message dicts for use with tokenizer.apply_chat_template()
    """
    system_prompt = SYSTEM_PROMPTS_RAG.get(variant, SYSTEM_PROMPT_RAG_BASE)
    user_content = _build_rag_user_content(
        input_metabolite,
        reaction_metabolites,
        pathway_metabolites,
        variant=variant,
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


@traceable(name="build_no_rag_prompt", run_type="chain")
def build_no_rag_prompt(
    input_metabolite: Dict,
    variant: str = "base",
) -> List[Dict[str, str]]:
    """
    Build the prompt WITHOUT RAG context.

    Args:
        input_metabolite: Input metabolite dict with 'text' key
        variant: Template variant ("base", "v1", "v2") for training diversity

    Returns:
        List of message dicts for use with tokenizer.apply_chat_template()
    """
    system_prompt = SYSTEM_PROMPTS_NO_RAG.get(variant, SYSTEM_PROMPT_NO_RAG_BASE)
    user_content = _build_no_rag_user_content(input_metabolite, variant=variant)

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


# =============================================================================
# Utility Functions
# =============================================================================

def get_random_variant(weights: Optional[List[float]] = None) -> str:
    """
    Get a random variant for training data diversity.

    Args:
        weights: Probability weights for [base, v1, v2]. Default: [0.5, 0.25, 0.25]

    Returns:
        Variant name ("base", "v1", or "v2")
    """
    import random

    variants = ["base", "v1", "v2"]
    weights = weights or [0.5, 0.25, 0.25]

    return random.choices(variants, weights=weights)[0]
