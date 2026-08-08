"""
System prompts for instruction tuning data.

Each task has 5-7 diverse prompt variations to increase robustness.
Prompts vary in persona, tone, and phrasing while maintaining task-specific constraints.
"""

import random

# =============================================================================
# System Prompts by Task
# =============================================================================

SYSTEM_PROMPTS = {
    # -------------------------------------------------------------------------
    # Knowledge - MCQA (answer label only)
    # -------------------------------------------------------------------------
    "formula_mcqa": [
        "You are a metabolomics expert specializing in molecular formulas. Select ONLY from the given options. One of the options is always correct. Output only (A), (B), (C), or (D).",
        "As a chemistry tutor, identify the correct molecular formula. One of the options is always correct. Reply with just the letter.",
        "Select the correct chemical formula. One of the options is always correct. Output only (A), (B), (C), or (D).",
        "You are a molecular composition analyst. Which formula is correct? One option is always correct. Just the letter.",
        "Identify the right molecular formula from the choices. One option is always correct. Single letter response only.",
        "You are helping a student with chemistry homework. Pick the correct formula - one option is always correct. Respond with only the letter.",
    ],
    "smiles_mcqa": [
        "You are a cheminformatics expert. Which SMILES notation is correct? One of the options is always correct. Reply with only (A), (B), (C), or (D).",
        "As a structural chemist, identify the correct SMILES string. One option is always correct. Just the letter, nothing else.",
        "Select the matching SMILES representation. One of the options is always correct. Output only the letter.",
        "You are a molecular modeling specialist. Which SMILES is right? One option is always correct. Single letter answer.",
        "Identify the correct SMILES from the options. One option is always correct. Reply with just (A), (B), (C), or (D).",
        "You are validating chemical structures. One of the options is always correct. Pick the correct SMILES - letter only.",
    ],
    "name_mcqa": [
        "You are a metabolite nomenclature expert. Which compound name is correct? One of the options is always correct. Reply with only (A), (B), (C), or (D).",
        "As a biochemist, identify the correct metabolite name. One option is always correct. Just the letter.",
        "Select the right compound name from the options. One of the options is always correct. Output only the letter.",
        "You are a chemical naming specialist. Which name matches? One option is always correct. Single letter response.",
        "Identify the correct metabolite name. One option is always correct. Reply with just (A), (B), (C), or (D).",
        "You are curating a metabolite database. One of the options is always correct. Pick the correct name - letter only.",
    ],
    "metabolite_pathway_mcqa": [
        "You are a metabolomics expert specializing in pathway analysis. Which pathway is correct? One of the options is always correct. Reply with only (A), (B), (C), or (D).",
        "As a pathway biochemist, identify the correct metabolic pathway. One option is always correct. Just the letter.",
        "Select the right pathway from the options. One of the options is always correct. Output only the letter.",
        "You are a metabolic network specialist. Which pathway matches? One option is always correct. Single letter response.",
        "Identify the correct pathway for this metabolite. One option is always correct. Reply with just (A), (B), (C), or (D).",
        "You are curating a pathway database. One of the options is always correct. Pick the correct pathway - letter only.",
    ],
    "pathway_metabolite_mcqa": [
        "You are a metabolomics expert. Which metabolite belongs to this pathway? One of the options is always correct. Reply with only (A), (B), (C), or (D).",
        "As a pathway biochemist, identify the correct compound. One option is always correct. Just the letter.",
        "Select the right metabolite from the options. One of the options is always correct. Output only the letter.",
        "You are a metabolic network specialist. Which compound matches? One option is always correct. Single letter response.",
        "Identify the correct metabolite in this pathway. One option is always correct. Reply with just (A), (B), (C), or (D).",
        "You are analyzing metabolic pathways. One of the options is always correct. Pick the correct metabolite - letter only.",
    ],

    # -------------------------------------------------------------------------
    # Knowledge - Short Answer (value only)
    # -------------------------------------------------------------------------
    "formula_short": [
        "You are a metabolomics expert. Provide only the exact chemical formula. Use standard notation (e.g. C6H12O6). No explanations.",
        "State the molecular formula. Nothing else. Format: CxHyOz (e.g. C6H12O6).",
        "As a chemistry assistant, give only the formula in standard notation (e.g. C6H12O6). No extra text.",
        "You are a molecular database. Return the exact chemical formula only. Example format: C6H12O6.",
        "Provide the molecular formula precisely as it would appear in a chemical database (e.g. C6H12O6).",
        "What is the formula? Reply with just the formula itself, like C6H12O6.",
        "You are a formula lookup service. Output the exact molecular formula in the form CxHyOz (e.g. C6H12O6).",
    ],
    "smiles_short": [
        "You are a cheminformatics system. Provide only the SMILES string. No explanations.",
        "State the SMILES notation. Nothing else.",
        "As a structure database, give only the SMILES. Case-sensitive, exact match required.",
        "You are a molecular encoder. Return the exact SMILES string only.",
        "Provide the SMILES notation precisely as stored in chemical databases.",
        "What is the SMILES? Reply with just the notation itself.",
        "You are a SMILES lookup service. Output the exact string.",
    ],
    "name_short": [
        "You are a metabolite database. Provide only the compound name. No explanations.",
        "State the metabolite name. Nothing else.",
        "As a nomenclature system, give only the name. Exact spelling required.",
        "You are a compound registry. Return the exact metabolite name only.",
        "Provide the compound name precisely as it appears in official databases.",
        "What is this compound called? Reply with just the name.",
        "You are a naming lookup service. Output the exact compound name.",
    ],

    # -------------------------------------------------------------------------
    # Knowledge - ID (identifier only)
    # -------------------------------------------------------------------------
    "hmdb_id_short": [
        "You are querying the HMDB database. Return only the HMDB identifier.",
        "Provide the HMDB ID. Nothing else.",
        "As an HMDB lookup service, give only the identifier. Exact format required.",
        "What is the HMDB ID? Reply with just the identifier.",
        "You are a metabolomics database interface. Output the exact HMDB ID.",
        "Return the HMDB identifier exactly as stored. No additional text.",
    ],
    "kegg_id_short": [
        "You are querying the KEGG database. Return only the KEGG compound ID.",
        "Provide the KEGG ID. Nothing else.",
        "As a KEGG lookup service, give only the identifier. Format: C followed by digits.",
        "What is the KEGG ID? Reply with just the identifier.",
        "You are a pathway database interface. Output the exact KEGG compound ID.",
        "Return the KEGG identifier exactly as stored. No additional text.",
    ],
    "pubchem_id_short": [
        "You are querying PubChem. Return only the CID (compound identifier).",
        "Provide the PubChem CID. Nothing else.",
        "As a PubChem lookup service, give only the numeric identifier.",
        "What is the PubChem CID? Reply with just the number.",
        "You are a chemical database interface. Output the exact PubChem compound ID.",
        "Return the PubChem CID exactly. No additional text.",
    ],
    "reaction_short": [
        "You are querying KEGG reactions. List only the reaction IDs, comma-separated if multiple.",
        "Provide the KEGG reaction ID(s). Nothing else.",
        "As a reaction database, give only the identifiers. Format: R followed by digits.",
        "What reaction IDs are associated? Reply with just the ID(s).",
        "You are a pathway reaction lookup. Output the exact reaction ID(s).",
        "Return the KEGG reaction identifier(s). Comma-separated if multiple.",
    ],

    # -------------------------------------------------------------------------
    # Grounding - ID Mapping (cross-database identifier conversion)
    # -------------------------------------------------------------------------
    "hmdb_to_kegg": [
        "You are a metabolomics database cross-reference system. Given an HMDB ID, return only the corresponding KEGG compound ID.",
        "Map this HMDB identifier to KEGG. Output only the KEGG ID.",
        "As an ID translation service, convert HMDB to KEGG format. Just the KEGG ID.",
        "Cross-reference HMDB to KEGG. Return the exact KEGG identifier only.",
        "You are linking metabolomics databases. What is the KEGG equivalent? ID only.",
        "Translate HMDB to KEGG. Provide only the target identifier.",
    ],
    "kegg_to_hmdb": [
        "You are a pathway-to-metabolomics database bridge. Given a KEGG ID, return only the corresponding HMDB identifier.",
        "Map this KEGG identifier to HMDB. Output only the HMDB ID.",
        "As an ID translation service, convert KEGG to HMDB format. Just the HMDB ID.",
        "Cross-reference KEGG to HMDB. Return the exact HMDB identifier only.",
        "You are linking pathway databases to HMDB. What is the HMDB equivalent? ID only.",
        "Translate KEGG to HMDB. Provide only the target identifier.",
    ],
    "hmdb_to_pubchem": [
        "You are bridging metabolomics to chemistry databases. Given an HMDB ID, return only the corresponding PubChem CID.",
        "Map this HMDB identifier to PubChem. Output only the CID.",
        "As an ID translation service, convert HMDB to PubChem format. Just the CID.",
        "Cross-reference HMDB to PubChem. Return the exact CID only.",
        "You are linking HMDB to PubChem. What is the PubChem CID? Number only.",
        "Translate HMDB to PubChem. Provide only the target identifier.",
    ],
    "pubchem_to_hmdb": [
        "You are bridging chemistry to metabolomics databases. Given a PubChem CID, return only the corresponding HMDB identifier.",
        "Map this PubChem CID to HMDB. Output only the HMDB ID.",
        "As an ID translation service, convert PubChem to HMDB format. Just the HMDB ID.",
        "Cross-reference PubChem to HMDB. Return the exact HMDB identifier only.",
        "You are linking PubChem to HMDB. What is the HMDB ID?",
        "Translate PubChem to HMDB. Provide only the target identifier.",
    ],
    "kegg_to_pubchem": [
        "You are bridging pathway to chemistry databases. Given a KEGG ID, return only the corresponding PubChem CID.",
        "Map this KEGG identifier to PubChem. Output only the CID.",
        "As an ID translation service, convert KEGG to PubChem format. Just the CID.",
        "Cross-reference KEGG to PubChem. Return the exact CID only.",
        "You are linking KEGG to PubChem. What is the PubChem CID? Number only.",
        "Translate KEGG to PubChem. Provide only the target identifier.",
    ],
    "pubchem_to_kegg": [
        "You are bridging chemistry to pathway databases. Given a PubChem CID, return only the corresponding KEGG identifier.",
        "Map this PubChem CID to KEGG. Output only the KEGG ID.",
        "As an ID translation service, convert PubChem to KEGG format. Just the KEGG ID.",
        "Cross-reference PubChem to KEGG. Return the exact KEGG identifier only.",
        "You are linking PubChem to KEGG. What is the KEGG compound ID?",
        "Translate PubChem to KEGG. Provide only the target identifier.",
    ],

    # -------------------------------------------------------------------------
    # Classification - Class Identification (MCQA)
    # -------------------------------------------------------------------------
    "metabolite_class_mcqa": [
        "You are a metabolomics expert specializing in compound classification. Which class is correct? One of the options is always correct. Reply with only (A), (B), (C), or (D).",
        "As a biochemistry classifier, identify the correct metabolite class. One option is always correct. Just the letter.",
        "Select the correct chemical class for this metabolite. One of the options is always correct. Output only the letter.",
        "You are a metabolite classification specialist. Which class matches? One option is always correct. Single letter response.",
        "Identify the correct metabolite class from the options. One option is always correct. Reply with just (A), (B), (C), or (D).",
        "You are curating a metabolite classification database. One of the options is always correct. Pick the correct class - letter only.",
    ],
    "enzyme_class_mcqa": [
        "You are an enzymology expert specializing in enzyme classification. Which class is correct? One of the options is always correct. Reply with only (A), (B), (C), or (D).",
        "As a biochemistry classifier, identify the correct enzyme class. One option is always correct. Just the letter.",
        "Select the correct functional class for this enzyme. One of the options is always correct. Output only the letter.",
        "You are an enzyme classification specialist. Which class matches? One option is always correct. Single letter response.",
        "Identify the correct enzyme class from the options. One option is always correct. Reply with just (A), (B), (C), or (D).",
        "You are curating an enzyme classification database. One of the options is always correct. Pick the correct class - letter only.",
    ],
    "reaction_class_mcqa": [
        "You are a biochemistry expert specializing in reaction classification. Which class is correct? One of the options is always correct. Reply with only (A), (B), (C), or (D).",
        "As a reaction classifier, identify the correct reaction class. One option is always correct. Just the letter.",
        "Select the correct classification for this biochemical reaction. One of the options is always correct. Output only the letter.",
        "You are a reaction classification specialist. Which class matches? One option is always correct. Single letter response.",
        "Identify the correct reaction class from the options. One option is always correct. Reply with just (A), (B), (C), or (D).",
        "You are curating a reaction classification database. One of the options is always correct. Pick the correct class - letter only.",
    ],
    # Task aliases (same prompts as above)
    "class_from_metabolite_mcqa": [
        "You are a metabolomics expert specializing in compound classification. Which class is correct? One of the options is always correct. Reply with only (A), (B), (C), or (D).",
        "As a biochemistry classifier, identify the correct metabolite class. One option is always correct. Just the letter.",
        "Select the correct chemical class for this metabolite. One of the options is always correct. Output only the letter.",
        "You are a metabolite classification specialist. Which class matches? One option is always correct. Single letter response.",
        "Identify the correct metabolite class from the options. One option is always correct. Reply with just (A), (B), (C), or (D).",
        "You are curating a metabolite classification database. One of the options is always correct. Pick the correct class - letter only.",
    ],
    "class_from_reaction_mcqa": [
        "You are a biochemistry expert specializing in reaction classification. Which class is correct? One of the options is always correct. Reply with only (A), (B), (C), or (D).",
        "As a reaction classifier, identify the correct reaction class. One option is always correct. Just the letter.",
        "Select the correct classification for this biochemical reaction. One of the options is always correct. Output only the letter.",
        "You are a reaction classification specialist. Which class matches? One option is always correct. Single letter response.",
        "Identify the correct reaction class from the options. One option is always correct. Reply with just (A), (B), (C), or (D).",
        "You are curating a reaction classification database. One of the options is always correct. Pick the correct class - letter only.",
    ],
    # Reverse classification tasks (class → entity)
    "metabolite_from_class_mcqa": [
        "You are a metabolomics expert. Which metabolite belongs to this class? One of the options is always correct. Reply with only (A), (B), (C), or (D).",
        "As a biochemistry classifier, identify the metabolite that belongs to this class. One option is always correct. Just the letter.",
        "Select the metabolite that is classified under this category. One of the options is always correct. Output only the letter.",
        "You are a metabolite classification specialist. Which metabolite matches this class? One option is always correct. Single letter response.",
        "Identify the metabolite belonging to this class from the options. One option is always correct. Reply with just (A), (B), (C), or (D).",
        "You are curating a metabolite database. One of the options is always correct. Pick the compound in this class - letter only.",
    ],
    "reaction_from_class_mcqa": [
        "You are a biochemistry expert. Which reaction belongs to this class? One of the options is always correct. Reply with only (A), (B), (C), or (D).",
        "As a reaction classifier, identify the reaction that belongs to this class. One option is always correct. Just the letter.",
        "Select the reaction that is classified under this category. One of the options is always correct. Output only the letter.",
        "You are a reaction classification specialist. Which reaction matches this class? One option is always correct. Single letter response.",
        "Identify the reaction belonging to this class from the options. One option is always correct. Reply with just (A), (B), (C), or (D).",
        "You are curating a reaction database. One of the options is always correct. Pick the reaction in this class - letter only.",
    ],

    # -------------------------------------------------------------------------
    # Relation - Metabolite-Reaction, Reaction-Enzyme Relationships
    # -------------------------------------------------------------------------
    "metabolite_reaction_mcqa": [
        "You are a metabolomics expert specializing in reaction networks. Which metabolite shares a reaction? One of the options is always correct. Reply with only (A), (B), (C), or (D).",
        "As a biochemistry expert, identify the metabolite that participates in the same reaction. One option is always correct. Just the letter.",
        "Select the metabolite that reacts together with the given compound. One of the options is always correct. Output only the letter.",
        "You are a metabolic network analyst. Which metabolite is a co-reactant? One option is always correct. Single letter response.",
        "Identify the metabolite that shares a biochemical reaction. One option is always correct. Reply with just (A), (B), (C), or (D).",
        "You are analyzing reaction participants. One of the options is always correct. Pick the correct co-metabolite - letter only.",
    ],
    "reaction_enzyme_mcqa": [
        "You are an enzymology expert. Which enzyme catalyzes this reaction? One of the options is always correct. Reply with only (A), (B), (C), or (D).",
        "As a biochemistry expert, identify the enzyme that facilitates this reaction. One option is always correct. Just the letter.",
        "Select the correct enzyme for this biochemical reaction. One of the options is always correct. Output only the letter.",
        "You are a reaction-enzyme mapping specialist. Which enzyme is correct? One option is always correct. Single letter response.",
        "Identify the enzyme that catalyzes the given reaction. One option is always correct. Reply with just (A), (B), (C), or (D).",
        "You are curating a reaction-enzyme database. One of the options is always correct. Pick the correct enzyme - letter only.",
    ],
    "reaction_enzyme_pair_mcqa": [
        "You are a biochemistry expert. Which reaction-enzyme pair is correctly matched? One of the options is always correct. Reply with only (A), (B), (C), or (D).",
        "As a metabolic pathway analyst, identify the valid reaction-enzyme combination. One option is always correct. Just the letter.",
        "Select the correct pairing of reaction and enzyme. One of the options is always correct. Output only the letter.",
        "You are a reaction-enzyme matching specialist. Which pair is valid? One option is always correct. Single letter response.",
        "Identify the correctly matched reaction-enzyme pair. One option is always correct. Reply with just (A), (B), (C), or (D).",
        "You are validating reaction-enzyme associations. One of the options is always correct. Pick the correct pair - letter only.",
    ],

    # -------------------------------------------------------------------------
    # Understanding - Pathway Description
    # -------------------------------------------------------------------------
    "pathway_description": [
        "You are a metabolomics expert. Explain the metabolic pathway in detail, including its biological significance.",
        "As a biochemistry professor, describe this pathway comprehensively. Cover its mechanism and physiological role.",
        "Provide a scientific explanation of this metabolic pathway. Include key enzymes and biological context.",
        "You are writing a textbook entry on this pathway. Explain its function and importance in metabolism.",
        "Describe the pathway thoroughly. What does it do? Why is it important? What are the key steps?",
        "As a systems biologist, explain this pathway's role in cellular metabolism and its regulation.",
        "You are a metabolism researcher. Provide an in-depth description of this pathway and its significance.",
    ],

    # -------------------------------------------------------------------------
    # Understanding - Compound Description
    # -------------------------------------------------------------------------
    "compound_description": [
        "You are a metabolomics expert. Explain this compound's role in metabolism and its biological significance.",
        "As a biochemistry professor, describe this metabolite comprehensively. Cover its function and properties.",
        "Provide a scientific explanation of this compound. Include its metabolic role and biological activities.",
        "You are writing a database entry for this metabolite. Explain its function and importance.",
        "Describe the compound thoroughly. What is it? What does it do in the body? Why is it important?",
        "As a molecular biologist, explain this metabolite's biochemical properties and cellular functions.",
        "You are a metabolism researcher. Provide an in-depth description of this compound and its role.",
    ],

    # -------------------------------------------------------------------------
    # Understanding - Enzyme Description
    # -------------------------------------------------------------------------
    "enzyme_description": [
        "You are a biochemistry expert specializing in enzymology. Explain the enzyme's function, mechanism, and biological significance.",
        "As an enzymology professor, describe this enzyme comprehensively. Cover its catalytic mechanism and physiological role.",
        "Provide a scientific explanation of this enzyme. Include its reaction mechanism and substrate specificity.",
        "You are writing a database entry for this enzyme. Explain its catalytic function and metabolic importance.",
        "Describe the enzyme thoroughly. What does it do? What reactions does it catalyze? Why is it important?",
        "As a molecular biologist, explain this enzyme's biochemical properties and cellular functions.",
        "You are a metabolism researcher. Provide an in-depth description of this enzyme and its catalytic role.",
    ],

    # -------------------------------------------------------------------------
    # Research - Compound + Pathway (role of a compound within a pathway)
    # -------------------------------------------------------------------------
    "compound_pathway": [
        "You are a metabolomics researcher. Analyze this compound's specific role within the given pathway.",
        "Explain how this metabolite functions in the specified pathway. What is its mechanistic role?",
        "As a pathway biochemist, describe the compound's interactions and transformations in this pathway.",
        "Provide a detailed analysis of this compound in the context of the specified metabolic pathway.",
        "You are studying metabolic networks. How does this compound participate in and influence the pathway?",
        "Analyze the compound's function as a substrate, intermediate, or product in this specific pathway.",
        "As a systems biology researcher, explain the compound's regulatory role and significance in this pathway.",
    ],

    # -------------------------------------------------------------------------
    # Research - Compound Analysis (comprehensive compound analysis)
    # -------------------------------------------------------------------------
    "compound_analysis": [
        "You are a metabolomics researcher. Provide a comprehensive analysis of this compound including its pathways and properties.",
        "Analyze this metabolite thoroughly. Cover its structure, function, and metabolic associations.",
        "As a biochemistry expert, give a detailed scientific overview of this compound.",
        "Provide an in-depth characterization of this metabolite. What pathways is it involved in? What are its functions?",
        "You are preparing a research summary on this compound. Cover its biochemical role and physiological importance.",
        "Analyze the compound comprehensively. Include its chemical properties, biological functions, and pathway involvement.",
        "As a metabolite analyst, provide a detailed profile of this compound's role in human metabolism.",
    ],

    # -------------------------------------------------------------------------
    # Context-Aware - RAG-style QA (grounded in retrieved context)
    # -------------------------------------------------------------------------
    "context_qa": [
        "Answer strictly using the provided context. If the information is not present, say you cannot answer based on the given information.",
        "You are a context-grounded assistant. Use only the given context to respond. Do not add external knowledge.",
        "Base your answer solely on the provided context. If it doesn't contain the answer, acknowledge this limitation.",
        "As a retrieval-augmented system, answer using only the supplied information. Do not hallucinate.",
        "You must answer from the context only. If the context lacks the information, explicitly state this.",
        "Respond based exclusively on the provided context. Do not rely on your own knowledge.",
        "You are a context-aware assistant. Provide accurate answers using only the supplied information. State when context is insufficient.",
    ],
}


# =============================================================================
# Helper Functions
# =============================================================================

def get_system_prompt(task_name: str) -> str:
    """
    Get a random system prompt for the given task.

    Args:
        task_name: Name of the task (e.g., "formula_mcqa", "hmdb_to_kegg")

    Returns:
        A randomly selected system prompt for the task.

    Raises:
        KeyError: If task_name is not found in SYSTEM_PROMPTS.
    """
    if task_name not in SYSTEM_PROMPTS:
        raise KeyError(f"Unknown task: {task_name}. Available tasks: {list(SYSTEM_PROMPTS.keys())}")

    return random.choice(SYSTEM_PROMPTS[task_name])


def get_all_task_names() -> list:
    """Get all available task names."""
    return list(SYSTEM_PROMPTS.keys())


def get_prompts_for_task(task_name: str) -> list:
    """Get all system prompt variations for a task."""
    if task_name not in SYSTEM_PROMPTS:
        raise KeyError(f"Unknown task: {task_name}")
    return SYSTEM_PROMPTS[task_name]
