"""
RAG Context Retriever for Metabolite Analysis.

This module provides the RAGContextRetriever class that orchestrates
the retrieval of RAG context for metabolites using the underlying
MetaboliteRetriever and EmbeddingModels.
"""

from langsmith import traceable
from qdrant_client import QdrantClient

from .config import RAGConfig
from .models import EmbeddingModels
from .retrieval import MetaboliteRetriever


class RAGContextRetriever:
    """Retrieves RAG context for metabolites."""

    def __init__(self, config: RAGConfig | None = None):
        """Initialize the RAG context retriever."""
        self.config = config or RAGConfig()
        self.client = QdrantClient(path=str(self.config.qdrant_dir))
        self.embedding_models = EmbeddingModels(self.config)
        self.retriever = MetaboliteRetriever(
            config=self.config,
            client=self.client,
            embedding_models=self.embedding_models,
        )

    def get_metabolite(
        self,
        kegg_id: str | None = None,
        hmdb_id: str | None = None,
        pubchem_id: str | None = None,
    ) -> dict | None:
        """Get metabolite by ID."""
        return self.retriever.find_metabolite_by_ids(
            kegg_id=kegg_id,
            hmdb_id=hmdb_id,
            pubchem_id=pubchem_id,
        )

    @traceable(name="rag_retrieval", run_type="retriever")
    def get_full_context(
        self,
        kegg_id: str | None = None,
        hmdb_id: str | None = None,
        pubchem_id: str | None = None,
        input_metabolite: dict | None = None,
        input_bio_emb=None,
        input_chem_emb=None,
        max_reaction_metabolites: int | None = None,
        max_pathways: int | None = None,
        metabolites_per_pathway: int | None = None,
        bio_weight: float | None = None,
        chem_weight: float | None = None,
        duplicate_similarity_threshold: float | None = None,
    ) -> dict | None:
        """
        Get full RAG context for a metabolite.

        Args:
            kegg_id: KEGG compound ID
            hmdb_id: HMDB ID
            pubchem_id: PubChem ID
            input_metabolite: Precomputed input metabolite dict (optional, looked up if None)
            input_bio_emb: Precomputed bio embedding (optional, computed if None)
            input_chem_emb: Precomputed chem embedding (optional, computed if None)
            max_reaction_metabolites: Max metabolites from reactions
            max_pathways: Max pathways to retrieve
            metabolites_per_pathway: Metabolites per pathway
            bio_weight: Weight for biological similarity
            chem_weight: Weight for chemical similarity
            duplicate_similarity_threshold: Threshold for duplicate detection

        Returns:
            Dict with RAG context or None
        """
        # Use config defaults if not specified
        max_reaction_metabolites = max_reaction_metabolites or self.config.max_reaction_metabolites
        max_pathways = max_pathways or self.config.max_pathways
        metabolites_per_pathway = metabolites_per_pathway or self.config.metabolites_per_pathway
        bio_weight = bio_weight if bio_weight is not None else self.config.bio_weight
        chem_weight = chem_weight if chem_weight is not None else self.config.chem_weight
        duplicate_similarity_threshold = duplicate_similarity_threshold or self.config.duplicate_similarity_threshold

        # Step 1: Use provided input_metabolite or look it up
        if input_metabolite is None:
            input_metabolite = self.get_metabolite(kegg_id, hmdb_id, pubchem_id)
        if input_metabolite is None:
            return None

        excluded_ids = {input_metabolite['id']}
        payload = input_metabolite.get('payload', {})
        for id_type in ['kegg_id', 'hmdb_id', 'pubchem_id']:
            val = payload.get(id_type)
            if val:
                if isinstance(val, list):
                    excluded_ids.update(val)
                else:
                    excluded_ids.add(val)

        # Step 2: Get reaction metabolites (with precomputed embeddings)
        reaction_metabolites = self.retriever.get_metabolites_from_reactions(
            input_metabolite=input_metabolite,
            excluded_metabolite_ids=excluded_ids,
            input_bio_emb=input_bio_emb,
            input_chem_emb=input_chem_emb,
            max_metabolites=max_reaction_metabolites,
            bio_weight=bio_weight,
            chem_weight=chem_weight,
            duplicate_threshold=duplicate_similarity_threshold,
        )

        for met in reaction_metabolites:
            excluded_ids.add(met['metabolite_id'])

        # Step 3: Get pathway metabolites (with precomputed embeddings)
        pathway_metabolites = self.retriever.get_metabolites_from_pathways(
            input_metabolite=input_metabolite,
            excluded_metabolite_ids=excluded_ids,
            input_bio_emb=input_bio_emb,
            input_chem_emb=input_chem_emb,
            max_pathways=max_pathways,
            metabolites_per_pathway=metabolites_per_pathway,
            bio_weight=bio_weight,
            chem_weight=chem_weight,
            duplicate_threshold=duplicate_similarity_threshold,
        )

        return {
            'input_metabolite': input_metabolite,
            'reaction_metabolites': reaction_metabolites,
            'pathway_metabolites': pathway_metabolites,
        }
