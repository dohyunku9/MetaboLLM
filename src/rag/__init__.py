"""
RAG (Retrieval-Augmented Generation) Package for Metabolite Analysis

This package provides a modular implementation for RAG-based
metabolite analysis using dual embeddings (ChemBERTa + PubMedBERT)
and Qdrant vector database.

Modules:
    - config: Configuration settings and environment setup
    - models: Model loading and embedding generation
    - retrieval: Database retrieval functions for metabolites, reactions, pathways
    - prompts: Prompt templates for LLM generation

IMPORTANT: The config module sets up environment variables at import time.
           This ensures HuggingFace/PyTorch caches are properly configured
           before any models are loaded.
"""

# Import config FIRST to set up environment variables before other imports
from .config import RAGConfig

# Now import other modules (after environment is configured)
from .models import EmbeddingModels
from .retrieval import MetaboliteRetriever
from .prompts import build_rag_prompt, build_no_rag_prompt
from .context import RAGContextRetriever
from .batch import BatchRAGProcessor

__all__ = [
    'RAGConfig',
    'EmbeddingModels',
    'MetaboliteRetriever',
    'RAGContextRetriever',
    'BatchRAGProcessor',
    'build_rag_prompt',
    'build_no_rag_prompt',
]

__version__ = '1.0.0'
