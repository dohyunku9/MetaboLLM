"""
Model loading and embedding generation module.

This module handles:
- Loading embedding models (ChemBERTa, PubMedBERT)
- Generating embeddings for text
- Computing similarity scores
"""

import hashlib
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from typing import Optional, List

from .config import RAGConfig


class EmbeddingModels:
    """
    Manager class for embedding models.
    
    Handles loading and using ChemBERTa and PubMedBERT models
    for generating chemical and biological embeddings.
    
    Attributes:
        config: RAGConfig instance with model settings
        chem_tokenizer: ChemBERTa tokenizer
        chem_model: ChemBERTa model
        bio_tokenizer: PubMedBERT tokenizer
        bio_model: PubMedBERT model
    """
    
    def __init__(self, config: RAGConfig, load_models: bool = True, cache_size: int = None):
        """
        Initialize EmbeddingModels.

        Args:
            config: RAGConfig instance with model settings
            load_models: Whether to load models immediately (default: True)
            cache_size: Maximum number of embeddings to cache (uses config if None)
        """
        self.config = config
        self.device = config.device

        self.chem_tokenizer = None
        self.chem_model = None
        self.bio_tokenizer = None
        self.bio_model = None

        # Embedding cache for performance optimization (from config or parameter)
        self._cache_size = cache_size if cache_size is not None else config.embedding_cache_size
        self._embedding_cache = {}
        self._cache_hits = 0
        self._cache_misses = 0

        if load_models:
            self.load_models()
    
    def load_models(self):
        """Load both embedding models."""
        self._load_chem_model()
        self._load_bio_model()
    
    def _load_chem_model(self):
        """Load ChemBERTa model."""
        print(f"Loading ChemBERTa model: {self.config.chem_model_name}...")
        self.chem_tokenizer = AutoTokenizer.from_pretrained(self.config.chem_model_name)
        self.chem_model = AutoModel.from_pretrained(self.config.chem_model_name).to(self.device)
        self.chem_model.eval()
        print("✓ ChemBERTa model loaded")
    
    def _load_bio_model(self):
        """Load PubMedBERT model."""
        print(f"Loading PubMedBERT model: {self.config.bio_model_name}...")
        self.bio_tokenizer = AutoTokenizer.from_pretrained(self.config.bio_model_name)
        self.bio_model = AutoModel.from_pretrained(self.config.bio_model_name).to(self.device)
        self.bio_model.eval()
        print("✓ PubMedBERT model loaded")
    
    def get_embedding(
        self,
        text: str,
        tokenizer,
        model,
        max_length: int = 512
    ) -> np.ndarray:
        """
        Generate embedding for text using specified model.
        
        Args:
            text: Input text to embed
            tokenizer: Model tokenizer
            model: Embedding model
            max_length: Maximum token length
        
        Returns:
            L2-normalized embedding as numpy array
        """
        if not text or not text.strip():
            return np.zeros(model.config.hidden_size)
        
        with torch.no_grad():
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding='longest'  # Dynamic padding instead of max_length
            ).to(self.device)
            
            outputs = model(**inputs)
            embedding = outputs.last_hidden_state.mean(dim=1).cpu().numpy()[0]
        
        # L2 normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    def get_chem_embedding(self, text: str) -> np.ndarray:
        """
        Generate chemical embedding using ChemBERTa.
        
        Args:
            text: Input text to embed
        
        Returns:
            Chemical embedding as numpy array
        """
        return self.get_embedding(text, self.chem_tokenizer, self.chem_model)
    
    def get_bio_embedding(self, text: str) -> np.ndarray:
        """
        Generate biological embedding using PubMedBERT.
        
        Args:
            text: Input text to embed
        
        Returns:
            Biological embedding as numpy array
        """
        return self.get_embedding(text, self.bio_tokenizer, self.bio_model)
    
    def compute_combined_similarity(
        self,
        query_text: str,
        target_text: str,
        bio_weight: Optional[float] = None,
        chem_weight: Optional[float] = None
    ) -> float:
        """
        Compute combined similarity score using both bio and chem embeddings.
        
        Args:
            query_text: Query metabolite description
            target_text: Target metabolite description
            bio_weight: Weight for biological similarity (uses config default if None)
            chem_weight: Weight for chemical similarity (uses config default if None)
        
        Returns:
            Combined similarity score
        """
        if bio_weight is None:
            bio_weight = self.config.bio_weight
        if chem_weight is None:
            chem_weight = self.config.chem_weight
        
        # Generate embeddings
        query_bio = self.get_bio_embedding(query_text)
        target_bio = self.get_bio_embedding(target_text)
        
        query_chem = self.get_chem_embedding(query_text)
        target_chem = self.get_chem_embedding(target_text)
        
        # Compute cosine similarities
        bio_sim = np.dot(query_bio, target_bio)
        chem_sim = np.dot(query_chem, target_chem)
        
        # Combine with weights
        combined_sim = (bio_sim * bio_weight) + (chem_sim * chem_weight)

        return combined_sim

    # =========================================================================
    # Embedding Cache Methods
    # =========================================================================

    def _get_cache_key(self, text: str, model_type: str) -> str:
        """Generate cache key from text hash and model type."""
        text_hash = hashlib.md5(text.encode()).hexdigest()
        return f"{model_type}:{text_hash}"

    def get_embedding_cached(
        self,
        text: str,
        tokenizer,
        model,
        model_type: str,
        max_length: int = 512
    ) -> np.ndarray:
        """
        Get embedding with caching support.

        Args:
            text: Input text to embed
            tokenizer: Model tokenizer
            model: Embedding model
            model_type: 'bio' or 'chem' for cache key
            max_length: Maximum token length

        Returns:
            L2-normalized embedding as numpy array
        """
        if not text or not text.strip():
            return np.zeros(model.config.hidden_size)

        cache_key = self._get_cache_key(text, model_type)

        if cache_key in self._embedding_cache:
            self._cache_hits += 1
            return self._embedding_cache[cache_key]

        self._cache_misses += 1

        # Compute embedding
        embedding = self.get_embedding(text, tokenizer, model, max_length)

        # Add to cache with size limit (FIFO eviction)
        if len(self._embedding_cache) >= self._cache_size:
            oldest_key = next(iter(self._embedding_cache))
            del self._embedding_cache[oldest_key]

        self._embedding_cache[cache_key] = embedding
        return embedding

    def get_bio_embedding_cached(self, text: str) -> np.ndarray:
        """Generate biological embedding with caching."""
        return self.get_embedding_cached(
            text, self.bio_tokenizer, self.bio_model, 'bio'
        )

    def get_chem_embedding_cached(self, text: str) -> np.ndarray:
        """Generate chemical embedding with caching."""
        return self.get_embedding_cached(
            text, self.chem_tokenizer, self.chem_model, 'chem'
        )

    def get_cache_stats(self) -> dict:
        """Return cache hit/miss statistics."""
        total = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / total if total > 0 else 0
        return {
            'hits': self._cache_hits,
            'misses': self._cache_misses,
            'hit_rate': hit_rate,
            'cache_size': len(self._embedding_cache)
        }

    def clear_cache(self):
        """Clear the embedding cache."""
        self._embedding_cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0

    # =========================================================================
    # Batch Embedding Methods
    # =========================================================================

    def get_embeddings_batch(
        self,
        texts: List[str],
        tokenizer,
        model,
        max_length: int = 512,
        batch_size: int = None
    ) -> np.ndarray:
        """
        Generate embeddings for multiple texts in batches.

        Args:
            texts: List of input texts to embed
            tokenizer: Model tokenizer
            model: Embedding model
            max_length: Maximum token length
            batch_size: Number of texts per batch (uses config if None)

        Returns:
            Array of shape (len(texts), hidden_size) with L2-normalized embeddings
        """
        if not texts:
            return np.array([])

        # Use config batch_size if not specified
        if batch_size is None:
            batch_size = self.config.embedding_batch_size

        hidden_size = model.config.hidden_size

        # Track valid texts and their indices
        valid_texts = []
        valid_indices = []
        for i, text in enumerate(texts):
            if text and text.strip():
                valid_texts.append(text)
                valid_indices.append(i)

        if not valid_texts:
            return np.zeros((len(texts), hidden_size))

        all_embeddings = []
        num_batches = (len(valid_texts) + batch_size - 1) // batch_size

        with torch.no_grad():
            for i in tqdm(range(0, len(valid_texts), batch_size), total=num_batches, desc="Embedding"):
                batch_texts = valid_texts[i:i + batch_size]

                inputs = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                    padding='longest',  # Dynamic padding for efficiency
                ).to(self.device)

                outputs = model(**inputs)

                # Mean pooling with attention mask
                attention_mask = inputs['attention_mask']
                hidden_states = outputs.last_hidden_state

                mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
                sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                embeddings = sum_embeddings / sum_mask

                all_embeddings.append(embeddings.cpu().numpy())

        # Concatenate all batches
        valid_embeddings = np.vstack(all_embeddings)

        # L2 normalize
        norms = np.linalg.norm(valid_embeddings, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1)
        valid_embeddings = valid_embeddings / norms

        # Reconstruct full array with zeros for empty texts
        result = np.zeros((len(texts), hidden_size))
        for idx, emb in zip(valid_indices, valid_embeddings):
            result[idx] = emb

        return result

    def get_bio_embeddings_batch(
        self,
        texts: List[str],
        batch_size: int = None
    ) -> np.ndarray:
        """Generate biological embeddings for multiple texts."""
        return self.get_embeddings_batch(
            texts, self.bio_tokenizer, self.bio_model, batch_size=batch_size
        )

    def get_chem_embeddings_batch(
        self,
        texts: List[str],
        batch_size: int = None
    ) -> np.ndarray:
        """Generate chemical embeddings for multiple texts."""
        return self.get_embeddings_batch(
            texts, self.chem_tokenizer, self.chem_model, batch_size=batch_size
        )

