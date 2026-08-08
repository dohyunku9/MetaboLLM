"""
Batch RAG Processor for efficient metabolite processing.

This module provides BatchRAGProcessor for 3-step batch processing:
1. Batch metabolite lookup
2. Batch embedding generation
3. Parallel RAG context retrieval
"""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, TypeVar

import numpy as np
from tqdm import tqdm

from .context import RAGContextRetriever

T = TypeVar('T')


class BatchRAGProcessor:
    """
    Batch processor for RAG context retrieval.

    Implements the optimized 3-step pattern:
    1. Batch metabolite lookup from Qdrant
    2. Batch embedding generation (GPU efficient)
    3. Parallel RAG context retrieval (I/O bound)
    """

    def __init__(
        self,
        retriever: RAGContextRetriever,
        num_workers: int = 8,
        embedding_batch_size: int = 32,
        verbose: bool = True,
    ):
        """
        Initialize BatchRAGProcessor.

        Args:
            retriever: RAGContextRetriever instance
            num_workers: Number of parallel workers for RAG retrieval
            embedding_batch_size: Batch size for embedding generation
            verbose: Whether to print progress messages
        """
        self.retriever = retriever
        self.num_workers = num_workers
        self.embedding_batch_size = embedding_batch_size
        self.verbose = verbose

    def _log(self, message: str) -> None:
        """Print message if verbose mode is enabled."""
        if self.verbose:
            print(message)

    def process_kegg_ids(
        self,
        kegg_ids: list[str],
        process_fn: Callable[[str, dict, np.ndarray, np.ndarray], T],
        show_progress: bool = True,
    ) -> tuple[list[T], dict]:
        """
        Process a list of KEGG IDs through the 3-step batch pipeline.

        Args:
            kegg_ids: List of KEGG compound IDs
            process_fn: Function to process each metabolite.
                       Signature: (kegg_id, metabolite_dict, bio_emb, chem_emb) -> T
            show_progress: Whether to show progress bars

        Returns:
            Tuple of (results list, timing stats dict)
        """
        timing = {}

        # Step 1: Batch lookup
        self._log(f"[Step 1/3] Batch lookup for {len(kegg_ids)} metabolites...")
        step1_start = time.time()
        metabolites_batch = self.retriever.retriever.find_metabolites_batch(kegg_ids)
        timing['step1'] = time.time() - step1_start

        valid_kegg_ids = [kid for kid in kegg_ids if kid in metabolites_batch]
        self._log(f"  Found {len(valid_kegg_ids)}/{len(kegg_ids)} metabolites ({timing['step1']:.2f}s)")

        if not valid_kegg_ids:
            return [], timing

        # Step 2: Batch embedding generation
        self._log(f"[Step 2/3] Generating embeddings (batch_size={self.embedding_batch_size})...")
        step2_start = time.time()

        all_texts = [metabolites_batch[kid]['text'] for kid in valid_kegg_ids]
        all_bio_embs = self.retriever.embedding_models.get_bio_embeddings_batch(
            all_texts, batch_size=self.embedding_batch_size
        )
        all_chem_embs = self.retriever.embedding_models.get_chem_embeddings_batch(
            all_texts, batch_size=self.embedding_batch_size
        )

        timing['step2'] = time.time() - step2_start
        self._log(f"  Generated {len(all_bio_embs)} embedding pairs ({timing['step2']:.2f}s)")

        # Step 3: Parallel processing
        self._log(f"[Step 3/3] Parallel processing ({self.num_workers} workers)...")
        step3_start = time.time()

        results = []
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {
                executor.submit(
                    process_fn,
                    kid,
                    metabolites_batch[kid],
                    bio_emb,
                    chem_emb,
                ): kid
                for kid, bio_emb, chem_emb in zip(valid_kegg_ids, all_bio_embs, all_chem_embs)
            }

            iterator = as_completed(futures)
            if show_progress:
                iterator = tqdm(iterator, total=len(futures), desc="Processing")

            for future in iterator:
                try:
                    result = future.result()
                    if result is not None:
                        results.append(result)
                except Exception as e:
                    kegg_id = futures[future]
                    self._log(f"  Warning: Failed to process {kegg_id}: {e}")

        timing['step3'] = time.time() - step3_start
        timing['total'] = timing['step1'] + timing['step2'] + timing['step3']

        self._log(f"  Collected {len(results)} results ({timing['step3']:.2f}s)")
        self._log(f"  Total time: {timing['total']:.2f}s")

        return results, timing

    def process_mixed_ids(
        self,
        id_records: list[tuple[str, str]],
        process_fn: Callable[[str, str, dict, np.ndarray, np.ndarray], T],
        show_progress: bool = True,
    ) -> tuple[list[T], dict]:
        """
        Process a list of mixed ID types through the 3-step batch pipeline.

        Args:
            id_records: List of (id_type, id_value) tuples.
                       id_type is one of "kegg_id", "hmdb_id", "pubchem_id"
            process_fn: Function to process each metabolite.
                       Signature: (id_type, id_value, metabolite_dict, bio_emb, chem_emb) -> T
            show_progress: Whether to show progress bars

        Returns:
            Tuple of (results list, timing stats dict)
        """
        timing = {}

        # Step 1: Batch lookup (individual lookups for mixed IDs)
        self._log(f"[Step 1/3] Looking up {len(id_records)} metabolites...")
        step1_start = time.time()

        valid_items = []  # (id_type, id_value, metabolite_dict)

        iterator = id_records
        if show_progress:
            iterator = tqdm(iterator, desc="Lookup")

        for id_type, id_value in iterator:
            met = self.retriever.retriever.find_metabolite_by_ids(**{id_type: id_value})
            if met is not None:
                valid_items.append((id_type, id_value, met))

        timing['step1'] = time.time() - step1_start
        self._log(f"  Found {len(valid_items)}/{len(id_records)} metabolites ({timing['step1']:.2f}s)")

        if not valid_items:
            return [], timing

        # Step 2: Batch embedding generation
        self._log(f"[Step 2/3] Generating embeddings (batch_size={self.embedding_batch_size})...")
        step2_start = time.time()

        all_texts = [item[2]['text'] for item in valid_items]
        all_bio_embs = self.retriever.embedding_models.get_bio_embeddings_batch(
            all_texts, batch_size=self.embedding_batch_size
        )
        all_chem_embs = self.retriever.embedding_models.get_chem_embeddings_batch(
            all_texts, batch_size=self.embedding_batch_size
        )

        timing['step2'] = time.time() - step2_start
        self._log(f"  Generated {len(all_bio_embs)} embedding pairs ({timing['step2']:.2f}s)")

        # Step 3: Parallel processing
        self._log(f"[Step 3/3] Parallel processing ({self.num_workers} workers)...")
        step3_start = time.time()

        results = []
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {
                executor.submit(
                    process_fn,
                    id_type,
                    id_value,
                    met,
                    bio_emb,
                    chem_emb,
                ): (id_type, id_value)
                for (id_type, id_value, met), bio_emb, chem_emb
                in zip(valid_items, all_bio_embs, all_chem_embs)
            }

            iterator = as_completed(futures)
            if show_progress:
                iterator = tqdm(iterator, total=len(futures), desc="Processing")

            for future in iterator:
                try:
                    result = future.result()
                    if result is not None:
                        results.append(result)
                except Exception as e:
                    id_type, id_value = futures[future]
                    self._log(f"  Warning: Failed to process {id_type}={id_value}: {e}")

        timing['step3'] = time.time() - step3_start
        timing['total'] = timing['step1'] + timing['step2'] + timing['step3']

        self._log(f"  Collected {len(results)} results ({timing['step3']:.2f}s)")
        self._log(f"  Total time: {timing['total']:.2f}s")

        return results, timing
