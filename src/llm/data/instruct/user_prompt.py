"""
User prompt templates (instruction templates) for instruction tuning data.

These templates are used to generate the 'instruction' field in training samples.
Each task category has multiple templates for diversity.
"""

import random

# =============================================================================
# Knowledge: Formula
# =============================================================================

FORMULA_MCQA_TEMPLATES = [
    "Choose the correct chemical formula for {name} from the options below.",
    "Which of the following is the molecular formula of {name}?",
    "Select the chemical formula that corresponds to {name}.",
    "Identify the correct formula for the compound {name}.",
    "What is the molecular formula of {name}? Choose from the options.",
]

FORMULA_SHORT_TEMPLATES = [
    "What is the chemical formula of {name}?",
    "Provide the molecular formula for {name}.",
    "State the chemical formula of the compound {name}.",
    "Give the formula for {name}.",
    "What formula represents {name}?",
]

# =============================================================================
# Knowledge: SMILES
# =============================================================================

SMILES_MCQA_TEMPLATES = [
    "Choose the correct SMILES notation for {name} from the options below.",
    "Which SMILES string represents {name}?",
    "Select the SMILES that corresponds to {name}.",
    "Identify the correct SMILES for the compound {name}.",
]

SMILES_SHORT_TEMPLATES = [
    "What is the SMILES notation for {name}?",
    "Provide the SMILES string for {name}.",
    "Give the SMILES representation of {name}.",
    "Write the SMILES for the compound {name}.",
]

# =============================================================================
# Knowledge: Name (formula/smiles → name)
# =============================================================================

NAME_MCQA_TEMPLATES = [
    "Which compound has the formula {formula}?",
    "Select the name of the compound with molecular formula {formula}.",
    "Identify the metabolite with the formula {formula}.",
    "What is the name of the compound represented by {formula}?",
]

NAME_SHORT_TEMPLATES = [
    "What is the name of the compound with formula {formula}?",
    "Identify the compound with molecular formula {formula}.",
    "Name the metabolite represented by {formula}.",
    "Which compound has the formula {formula}?",
]

# =============================================================================
# Knowledge: IDs
# =============================================================================

HMDB_ID_SHORT_TEMPLATES = [
    "What is the HMDB ID of {name}?",
    "Provide the HMDB identifier for {name}.",
    "Give the HMDB database ID for the compound {name}.",
]

KEGG_ID_SHORT_TEMPLATES = [
    "What is the KEGG ID of {name}?",
    "Provide the KEGG compound identifier for {name}.",
    "Give the KEGG ID for {name}.",
]

PUBCHEM_ID_SHORT_TEMPLATES = [
    "What is the PubChem ID of {name}?",
    "Provide the PubChem compound identifier for {name}.",
    "Give the PubChem CID for {name}.",
]

# =============================================================================
# Knowledge: Reaction
# =============================================================================

REACTION_SHORT_TEMPLATES = [
    "What reactions is {name} involved in?",
    "List the KEGG reaction IDs for {name}.",
    "Which reactions include the compound {name}?",
]

# =============================================================================
# Grounding: ID Mapping
# =============================================================================

HMDB_TO_KEGG_TEMPLATES = [
    "What is the KEGG ID for the compound with HMDB ID {hmdb_id}?",
    "Convert HMDB ID {hmdb_id} to its KEGG equivalent.",
    "Find the KEGG compound identifier for HMDB {hmdb_id}.",
    "Map {hmdb_id} to its corresponding KEGG ID.",
    "Which KEGG ID corresponds to HMDB {hmdb_id}?",
]

KEGG_TO_HMDB_TEMPLATES = [
    "What is the HMDB ID for the compound with KEGG ID {kegg_id}?",
    "Convert KEGG ID {kegg_id} to its HMDB equivalent.",
    "Find the HMDB identifier for KEGG {kegg_id}.",
    "Map {kegg_id} to its corresponding HMDB ID.",
    "Which HMDB ID corresponds to KEGG {kegg_id}?",
]

HMDB_TO_PUBCHEM_TEMPLATES = [
    "What is the PubChem ID for the compound with HMDB ID {hmdb_id}?",
    "Convert HMDB ID {hmdb_id} to its PubChem equivalent.",
    "Find the PubChem CID for HMDB {hmdb_id}.",
    "Map {hmdb_id} to its corresponding PubChem ID.",
]

PUBCHEM_TO_HMDB_TEMPLATES = [
    "What is the HMDB ID for the compound with PubChem ID {pubchem_id}?",
    "Convert PubChem ID {pubchem_id} to its HMDB equivalent.",
    "Find the HMDB identifier for PubChem {pubchem_id}.",
    "Map {pubchem_id} to its corresponding HMDB ID.",
]

KEGG_TO_PUBCHEM_TEMPLATES = [
    "What is the PubChem ID for KEGG compound {kegg_id}?",
    "Convert KEGG ID {kegg_id} to PubChem CID.",
    "Find the PubChem identifier for KEGG {kegg_id}.",
    "Map {kegg_id} to its corresponding PubChem ID.",
]

PUBCHEM_TO_KEGG_TEMPLATES = [
    "What is the KEGG ID for PubChem compound {pubchem_id}?",
    "Convert PubChem ID {pubchem_id} to KEGG ID.",
    "Find the KEGG identifier for PubChem {pubchem_id}.",
    "Map {pubchem_id} to its corresponding KEGG ID.",
]

# =============================================================================
# Knowledge: Metabolite-Pathway Relationships
# =============================================================================

METABOLITE_PATHWAY_MCQA_TEMPLATES = [
    "Which metabolic pathway involves {name}?",
    "Select the pathway that includes {name}.",
    "In which pathway does {name} participate?",
    "Identify the metabolic pathway associated with {name}.",
    "{name} is involved in which of the following pathways?",
]

PATHWAY_METABOLITE_MCQA_TEMPLATES = [
    "Which metabolite is part of the {pathway_name}?",
    "Select a compound involved in the {pathway_name}.",
    "Identify a metabolite from the {pathway_name}.",
    "Which of the following compounds participates in the {pathway_name}?",
    "Name a metabolite that is found in the {pathway_name}.",
]

# =============================================================================
# Understanding: Descriptions
# =============================================================================

PATHWAY_DESC_TEMPLATES = [
    "Provide a comprehensive scientific summary of the {pathway_name} pathway, including its biological significance.",
    "Describe the {pathway_name} pathway and its role in metabolism.",
    "Explain the biological function and mechanism of the {pathway_name} pathway.",
    "What is the {pathway_name} pathway and why is it important?",
    "Give a detailed explanation of the {pathway_name} metabolic pathway.",
]

COMPOUND_DESC_TEMPLATES = [
    "Explain the role of {name} in human metabolism.",
    "Describe the biochemical function of {name}.",
    "What is the biological significance of {name}?",
    "Provide a scientific summary of {name} and its metabolic role.",
    "How does {name} participate in cellular metabolism?",
]

ENZYME_DESC_TEMPLATES = [
    "Describe the enzyme {enzyme_name} and its biochemical function.",
    "Explain the role and mechanism of the enzyme {enzyme_name}.",
    "What is the biochemical function of {enzyme_name}?",
    "Provide a scientific description of the enzyme {enzyme_name}.",
    "How does the enzyme {enzyme_name} work and what reactions does it catalyze?",
]

# =============================================================================
# Research: Compound + Pathway
# =============================================================================

COMPOUND_PATHWAY_TEMPLATES = [
    "Write a research-oriented summary explaining the biological significance of {name} in the {pathway_name} pathway.",
    "Provide a comprehensive scientific analysis of {name}, including its role in the {pathway_name} pathway.",
    "Describe {name} and its function within the {pathway_name} metabolic pathway.",
    "Explain how {name} participates in {pathway_name} and its biochemical importance.",
    "Give a detailed scientific overview of {name} in the context of {pathway_name}.",
]

COMPOUND_ANALYSIS_TEMPLATES = [
    "Provide a comprehensive scientific analysis of {name}, including its metabolic pathways and biochemical properties.",
    "Describe {name} in detail, covering its biological role, associated pathways, and chemical characteristics.",
    "Write a scientific summary of {name}, including its function in metabolism and related pathways.",
    "Explain the biochemical significance of {name} and the metabolic pathways it is involved in.",
]

# =============================================================================
# Classification: Class Identification (MCQA)
# =============================================================================

METABOLITE_CLASS_MCQA_TEMPLATES = [
    "Which metabolite class does {name} belong to?",
    "Select the correct classification for the metabolite {name}.",
    "Identify the chemical class of {name} from the options below.",
    "What class of metabolite is {name}?",
    "Choose the correct metabolite class for {name}.",
]

ENZYME_CLASS_MCQA_TEMPLATES = [
    "Which enzyme class does {enzyme_name} belong to?",
    "Select the correct classification for the enzyme {enzyme_name}.",
    "Identify the functional class of {enzyme_name} from the options below.",
    "What class of enzyme is {enzyme_name}?",
    "Choose the correct enzyme classification for {enzyme_name}.",
]

REACTION_CLASS_MCQA_TEMPLATES = [
    "Which reaction class does {reaction_name} belong to?",
    "Select the correct classification for the reaction {reaction_name}.",
    "Identify the reaction class of {reaction_name} from the options below.",
    "What class of biochemical reaction is {reaction_name}?",
    "Choose the correct reaction classification for {reaction_name}.",
]

# Reverse classification: class → metabolite
METABOLITE_FROM_CLASS_MCQA_TEMPLATES = [
    "Which of the following metabolites belongs to the class {class_name}?",
    "Select the metabolite that is classified under {class_name}.",
    "Identify which metabolite belongs to the {class_name} class.",
    "Which metabolite is a member of the {class_name} class?",
    "Choose the metabolite that falls under the {class_name} classification.",
]

# Reverse classification: class → reaction
REACTION_FROM_CLASS_MCQA_TEMPLATES = [
    "Which of the following reactions belongs to the class {class_name}?",
    "Select the reaction that is classified under {class_name}.",
    "Identify which reaction belongs to the {class_name} class.",
    "Which reaction is a member of the {class_name} class?",
    "Choose the reaction that falls under the {class_name} classification.",
]

# =============================================================================
# Relation: Metabolite-Reaction, Reaction-Enzyme Relationships
# =============================================================================

METABOLITE_REACTION_MCQA_TEMPLATES = [
    "Which metabolite participates in the same reaction as {name}?",
    "Select the compound that shares a biochemical reaction with {name}.",
    "Identify a metabolite that is involved in the same reaction as {name}.",
    "Which of the following metabolites reacts together with {name}?",
    "Choose the metabolite that co-participates in a reaction with {name}.",
]

REACTION_ENZYME_MCQA_TEMPLATES = [
    "Which enzyme catalyzes the following reaction?\n{definition}",
    "Identify the enzyme that facilitates this reaction:\n{definition}",
    "Select the enzyme responsible for catalyzing:\n{definition}",
    "Which enzyme is involved in the following biochemical reaction?\n{definition}",
    "Choose the enzyme that catalyzes this reaction:\n{definition}",
]

REACTION_ENZYME_PAIR_MCQA_TEMPLATES = [
    "Which reaction-enzyme pair is correctly matched?",
    "Select the correct pairing of reaction and its catalyzing enzyme.",
    "Identify the valid reaction-enzyme combination from the options below.",
    "Which of the following shows a reaction with its correct enzyme?",
    "Choose the correctly matched reaction and enzyme pair.",
]

# =============================================================================
# Context-Aware: RAG-style QA
# =============================================================================

CONTEXT_QA_TEMPLATES = [
    "Based on the context above, explain the role of {name} in metabolism and its relationship to the mentioned pathways.",
    "Using the provided information, describe the biochemical significance of {name}.",
    "Given the context, summarize how {name} interacts with the related metabolites and pathways.",
    "From the information above, explain the biological function of {name} and its metabolic connections.",
    "Based on the context, provide a comprehensive analysis of {name} including its pathway associations.",
]

# =============================================================================
# Reasoning: Triple Extraction (for reference, used in create_reasoning_data.py)
# =============================================================================

REASONING_TEMPLATES = [
    "Extract the (compound, relation, pathway) triple from the following sentence.",
    "Identify the metabolite-pathway relationship in the following text and express it as a triple.",
    "From the sentence below, extract the structured relationship: (subject, predicate, object).",
    "Parse the following statement and return the (compound, relation, pathway) tuple.",
]


# =============================================================================
# Helper Functions
# =============================================================================

def get_template(template_list: list) -> str:
    """Get a random template from the list."""
    return random.choice(template_list)


# Template name to list mapping for programmatic access
TEMPLATE_MAP = {
    # Knowledge
    "formula_mcqa": FORMULA_MCQA_TEMPLATES,
    "formula_short": FORMULA_SHORT_TEMPLATES,
    "smiles_mcqa": SMILES_MCQA_TEMPLATES,
    "smiles_short": SMILES_SHORT_TEMPLATES,
    "name_mcqa": NAME_MCQA_TEMPLATES,
    "name_short": NAME_SHORT_TEMPLATES,
    "hmdb_id_short": HMDB_ID_SHORT_TEMPLATES,
    "kegg_id_short": KEGG_ID_SHORT_TEMPLATES,
    "pubchem_id_short": PUBCHEM_ID_SHORT_TEMPLATES,
    "reaction_short": REACTION_SHORT_TEMPLATES,
    "metabolite_pathway_mcqa": METABOLITE_PATHWAY_MCQA_TEMPLATES,
    "pathway_metabolite_mcqa": PATHWAY_METABOLITE_MCQA_TEMPLATES,
    # Grounding
    "hmdb_to_kegg": HMDB_TO_KEGG_TEMPLATES,
    "kegg_to_hmdb": KEGG_TO_HMDB_TEMPLATES,
    "hmdb_to_pubchem": HMDB_TO_PUBCHEM_TEMPLATES,
    "pubchem_to_hmdb": PUBCHEM_TO_HMDB_TEMPLATES,
    "kegg_to_pubchem": KEGG_TO_PUBCHEM_TEMPLATES,
    "pubchem_to_kegg": PUBCHEM_TO_KEGG_TEMPLATES,
    # Understanding
    "pathway_description": PATHWAY_DESC_TEMPLATES,
    "compound_description": COMPOUND_DESC_TEMPLATES,
    "enzyme_description": ENZYME_DESC_TEMPLATES,
    # Classification
    "metabolite_class_mcqa": METABOLITE_CLASS_MCQA_TEMPLATES,
    "enzyme_class_mcqa": ENZYME_CLASS_MCQA_TEMPLATES,
    "reaction_class_mcqa": REACTION_CLASS_MCQA_TEMPLATES,
    "class_from_metabolite_mcqa": METABOLITE_CLASS_MCQA_TEMPLATES,  # alias
    "metabolite_from_class_mcqa": METABOLITE_FROM_CLASS_MCQA_TEMPLATES,
    "class_from_reaction_mcqa": REACTION_CLASS_MCQA_TEMPLATES,  # alias
    "reaction_from_class_mcqa": REACTION_FROM_CLASS_MCQA_TEMPLATES,
    # Relation
    "metabolite_reaction_mcqa": METABOLITE_REACTION_MCQA_TEMPLATES,
    "reaction_enzyme_mcqa": REACTION_ENZYME_MCQA_TEMPLATES,
    "reaction_enzyme_pair_mcqa": REACTION_ENZYME_PAIR_MCQA_TEMPLATES,
    # Research
    "compound_pathway": COMPOUND_PATHWAY_TEMPLATES,
    "compound_analysis": COMPOUND_ANALYSIS_TEMPLATES,
    # Context-Aware
    "context_qa": CONTEXT_QA_TEMPLATES,
    # Reasoning
    "reasoning": REASONING_TEMPLATES,
}


def get_user_prompt(task_name: str, **kwargs) -> str:
    """
    Get a formatted user prompt for the given task.

    Args:
        task_name: Name of the task (e.g., "formula_mcqa", "hmdb_to_kegg")
        **kwargs: Variables to format the template (e.g., name="Glucose")

    Returns:
        Formatted instruction string.

    Raises:
        KeyError: If task_name is not found.
    """
    if task_name not in TEMPLATE_MAP:
        raise KeyError(f"Unknown task: {task_name}. Available: {list(TEMPLATE_MAP.keys())}")

    template = random.choice(TEMPLATE_MAP[task_name])
    return template.format(**kwargs)
