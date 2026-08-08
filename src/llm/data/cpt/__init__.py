"""
CPT (Continued Pre-Training) data generation for Metabolite LLM.
"""

from .templates import (
    TEMPLATES_COMPOUND,
    TEMPLATES_PATHWAY,
    TEMPLATES_PATHWAY_INSERTION,
    TEMPLATES_COMBINE_DESC,
    TEMPLATES_REACTION,
    TEMPLATES_REACTION_CLASSIFICATION_BOTH,
    TEMPLATES_REACTION_CLASSIFICATION_LEVEL1,
    TEMPLATES_REACTION_CLASSIFICATION_LEVEL2,
    TEMPLATES_ENZYME_INSERTION_WITH_COMMENT,
    TEMPLATES_ENZYME_INSERTION_NAME_ONLY,
    TEMPLATES_ENZYME_COMMENT_ATTRIBUTION,
    get_compound_template,
    get_pathway_template,
    get_pathway_insertion_template,
    get_combine_desc_template,
    get_reaction_template,
    get_reaction_classification_template,
    get_enzyme_insertion_template,
    get_enzyme_comment_attribution_template,
)
