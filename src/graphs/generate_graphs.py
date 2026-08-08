"""
Graph Edge List Generation for GNN Input

This module generates edge lists from metabolite dataframes for Graph Neural Network (GNN) input.
It supports two similarity computation modes and two edge selection methods.

KEY FEATURES:
=============
1. Similarity Matrix Generation:
   - Embedding-based: Uses PubMedBERT embeddings to compute semantic similarity
   - Random-based: Generates random similarity (uniform [0,1]) for baseline comparison
   
2. Edge Selection Methods:
   - 'topk': Select edges with highest similarity scores
   - 'mst_topk': Use Minimum Spanning Tree to ensure connectivity, then add top-k edges
   
3. Configurable Parameters:
   - num_edges: Total number of edges to generate (hyperparameter)
   - use_random_graph: Boolean flag to switch between embedding-based and random similarity
   - random_state: Random seed for reproducibility (used with random similarity)

OUTPUT FORMAT:
==============
Edge lists are generated with three columns suitable for GNN frameworks:
- source: Source node index
- target: Target node index  
- weight: Edge weight (similarity score)

Supported output formats: CSV, Parquet, TXT (space-separated), NumPy (.npy)

USAGE EXAMPLES:
===============

# Example 1: Generate edges using embedding-based similarity
generator = GraphGenerator(
    data_path='data/dataset/case1/final_input_df.parquet',
    use_random_graph=False
)
edge_list = generator.generate_edge_list(num_edges=2000, method='topk')

# Example 2: Generate edges using random similarity with specific seed
generator = GraphGenerator(
    data_path='data/dataset/case1/final_input_df.parquet',
    use_random_graph=True,
    random_state=42
)
edge_list = generator.generate_edge_list(num_edges=2000, method='mst_topk')

# Example 3: Generate multiple configurations at once
edge_lists = generator.generate_all_edge_lists(
    num_edges_list=[200, 500, 1000],
    methods=['topk', 'mst_topk'],
    output_dir='graph_data'
)

The GNN tensor bundles consumed by training are produced by prepare_gnn_data,
which takes a CaseSpec (Case1Spec / Case2Spec) describing the case-specific
source layout. Run it via run_generate.py --case {1,2}.
"""

import numpy as np
import pandas as pd
import torch
import json
from itertools import combinations
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Union
import networkx as nx
from scipy.spatial.distance import squareform, pdist
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import spearmanr
from tqdm import tqdm

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
# NOTE: rag.config / rag.models are imported lazily inside __init__ (only when
# embeddings are actually needed), so this module can be imported and the
# random / pathway / reaction / correlation graph modes run without the LLM/RAG
# stage present. Embedding mode still requires the `rag` package (src/rag/) on
# the path -- run from the repo root with PYTHONPATH=src.


# Case2 age covariate: the MTBLS136 sample sheet stores age only as 5-year ranges,
# so each range is mapped to a single representative continuous value
# (<=55 -> 53, otherwise the midpoint of the range).
CASE2_AGE_RANGE_TO_VALUE = {
    '<=55': 53.0,
    '56-60': 58.0,
    '61-65': 63.0,
    '66-70': 68.0,
    '71-75': 73.0,
    '76-80': 78.0,
    '81-85': 83.0,
}


def _build_case2_age_covariates(patient_ids, sample_sheet_path):
    """Build an (N, 1) float32 age covariate array aligned to patient_ids order.

    Reads the MTBLS136 sample sheet (`Sample Name` -> `Factor Value[AgeAtBloodDraw]`)
    and maps each 5-year range to a representative value (CASE2_AGE_RANGE_TO_VALUE).
    Raises ValueError if any patient has no usable age range (fail-loud).
    """
    import csv

    age_map = {}
    with open(sample_sheet_path, newline='') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            rng = row['Factor Value[AgeAtBloodDraw]']
            if rng in CASE2_AGE_RANGE_TO_VALUE:
                age_map[row['Sample Name']] = CASE2_AGE_RANGE_TO_VALUE[rng]

    missing = [str(p) for p in patient_ids if str(p) not in age_map]
    if missing:
        raise ValueError(
            f"{len(missing)} case2 patient(s) have no usable age range in "
            f"{sample_sheet_path}, e.g. {missing[:5]}"
        )

    ages = np.array([age_map[str(p)] for p in patient_ids], dtype=np.float32)
    return ages.reshape(-1, 1)


def _normalize_id(value, namespace: str):
    """Normalize a single compound id for cross-source matching.

    - hmdb: 'HMDB' + digits are zero-padded to 7 digits so short/long forms
      match (e.g. 'HMDB00374' and 'HMDB0000374' both -> 'HMDB0000374').
    - kegg/pubchem: returned as plain str.
    Returns None for None/NaN/empty values.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip()
    if not s:
        return None
    if namespace == 'hmdb' and s.startswith('HMDB'):
        digits = s[4:]
        if digits.isdigit():
            return 'HMDB' + digits.zfill(7)
    return s


def _iter_ids(raw):
    """Yield individual ids from a node cell.

    A cell may be a scalar id (case1) or an array/list of alias ids
    (case2 hmdb, e.g. array(['HMDB0028854', 'HMDB28854'])). None/NaN is
    skipped. Scalars are yielded as-is.
    """
    if raw is None:
        return
    if isinstance(raw, (list, tuple, np.ndarray)):
        for v in raw:
            yield v
    else:
        yield raw


# =========================================================================
# Case specifications
# =========================================================================
# The two case studies differ in exactly three places: how the source tables
# are loaded, how per-patient node features are assembled, and where the
# covariates/outcome come from. Everything else -- edge generation, correlation
# edges, saving, metadata -- is identical and lives in GraphGenerator.
# A CaseSpec supplies those three pieces; adding a case means adding a subclass.


class CaseSpec:
    """Per-case source loading and node/covariate assembly.

    Subclasses fill in `load`, `build_node_features` and `build_covariates_outcome`.
    `name`, `node_input_features` and `covariate_columns` are recorded in metadata.
    """

    name: str = None
    node_input_features: List[str] = None
    covariate_columns: List[str] = None

    def load(self) -> None:
        """Read the case's source tables into instance attributes."""
        raise NotImplementedError

    def build_node_features(self, node_df: pd.DataFrame, mt_to_nodes: Dict,
                            num_nodes: int) -> Tuple[np.ndarray, List]:
        """Return (node_input_all [P, N, F] float32, patient_ids)."""
        raise NotImplementedError

    def build_covariates_outcome(self, patient_ids: List) -> Tuple[np.ndarray, np.ndarray]:
        """Return (covariates [P, C] float32, outcome [P] float32)."""
        raise NotImplementedError


class Case1Spec(CaseSpec):
    """case1: long format, two timepoints, raw V1/V2 with zeros retained.

    No diff column is precomputed: the half-min replacement value must be
    derived from the training fold only, which is unknowable at graph-generation
    time. Imputation + log2 + diff happen later, per fold, in the training script.
    """

    name = 'case1'
    node_input_features = ['V1', 'V2']
    covariate_columns = ['age', 'sex', 'bmi', 'steroid', 'dulaglutide', 'surgery', 'vasopressors']
    outcome_column = 'outcome'

    def __init__(
        self,
        metabolite_path: str = 'data/dataset/case1/metabolite_df.parquet',
        covariate_path: str = 'data/dataset/case1/covariate.parquet',
    ):
        self.metabolite_path = metabolite_path
        self.covariate_path = covariate_path
        self.metabolite_df = None
        self.covariate_df = None

    def load(self) -> None:
        self.metabolite_df = pd.read_parquet(self.metabolite_path)
        print(f"  ✓ Loaded metabolite_df: {len(self.metabolite_df)} rows")
        print(f"    Index name: {self.metabolite_df.index.name}")
        print(f"    Columns: {list(self.metabolite_df.columns)}")

        self.covariate_df = pd.read_parquet(self.covariate_path)
        print(f"  ✓ Loaded covariate: {len(self.covariate_df)} rows")
        print(f"    Index name: {self.covariate_df.index.name}")
        print(f"    Columns: {list(self.covariate_df.columns)}")

    def build_node_features(self, node_df, mt_to_nodes, num_nodes):
        metabolite_df = self.metabolite_df

        # Long format: the index repeats per patient, so de-duplicate it.
        patient_ids = metabolite_df.index.unique().tolist()
        num_patients = len(patient_ids)
        print(f"  Found {num_patients} unique patients in metabolite_df")

        node_input_all = np.zeros((num_patients, num_nodes, 2), dtype=np.float32)

        for patient_idx, patient_id in enumerate(patient_ids):
            patient_data = metabolite_df.loc[patient_id]

            matched_nodes = 0
            for idx in range(len(patient_data)):
                row = patient_data.iloc[idx]
                mt_val = row['mt']
                if mt_val in mt_to_nodes:
                    for node_idx in mt_to_nodes[mt_val]:
                        node_input_all[patient_idx, node_idx, 0] = row['V1']
                        node_input_all[patient_idx, node_idx, 1] = row['V2']
                        matched_nodes += 1

            if patient_idx == 0:
                print(f"  Patient {patient_id}: Matched {matched_nodes}/{num_nodes} nodes")

        print(f"  ✓ Processed {num_patients} patients with node features")
        return node_input_all, patient_ids

    def build_covariates_outcome(self, patient_ids):
        aligned = self.covariate_df.loc[patient_ids]
        covariates = aligned[self.covariate_columns].values.astype(np.float32)
        outcome = aligned[self.outcome_column].values.astype(np.float32)
        return covariates, outcome


class Case2Spec(CaseSpec):
    """case2: wide format, single timepoint, age covariate from the MTBLS136 sample sheet.

    The outcome lives in the metabolite table itself; age is the only covariate
    and comes from 5-year ranges in the sample sheet (see CASE2_AGE_RANGE_TO_VALUE).
    """

    name = 'case2'
    node_input_features = ['metabolite_value']
    covariate_columns = ['age']
    outcome_column = 'outcome'

    def __init__(
        self,
        metabolite_path: str = 'data/dataset/case2/case2_metabolite_df.parquet',
        sample_sheet_path: str = 'data/dataset/case2/s_MTBLS136.txt',
    ):
        self.metabolite_path = metabolite_path
        self.sample_sheet_path = sample_sheet_path
        self.metabolite_df = None
        self.metabolite_columns = None

    def load(self) -> None:
        self.metabolite_df = pd.read_parquet(self.metabolite_path)
        print(f"  ✓ Loaded case2_metabolite_df: {self.metabolite_df.shape}")
        print(f"    Index name: {self.metabolite_df.index.name}")

        if self.outcome_column not in self.metabolite_df.columns:
            raise ValueError(
                f"Outcome column '{self.outcome_column}' not found in {self.metabolite_path}"
            )

        self.metabolite_columns = [
            col for col in self.metabolite_df.columns if col != self.outcome_column
        ]
        print(f"    Metabolite columns: {len(self.metabolite_columns)}")
        print(f"    First few columns: {self.metabolite_columns[:5]}...")

    def build_node_features(self, node_df, mt_to_nodes, num_nodes):
        metabolite_df = self.metabolite_df

        # Wide format: one row per patient, so the index is already unique.
        patient_ids = metabolite_df.index.tolist()
        num_patients = len(patient_ids)
        print(f"  Found {num_patients} patients in case2_metabolite_df")

        node_input_all = np.zeros((num_patients, num_nodes, 1), dtype=np.float32)

        matched_mt_count = 0
        for mt_val, node_indices in mt_to_nodes.items():
            if mt_val in self.metabolite_columns:
                matched_mt_count += 1
                for patient_idx in range(num_patients):
                    metabolite_value = metabolite_df.iloc[patient_idx][mt_val]
                    for node_idx in node_indices:
                        node_input_all[patient_idx, node_idx, 0] = metabolite_value

        print(f"  ✓ Matched {matched_mt_count}/{len(mt_to_nodes)} mt values to columns")
        print(f"  ✓ Processed {num_patients} patients with node features")
        return node_input_all, patient_ids

    def build_covariates_outcome(self, patient_ids):
        covariates = _build_case2_age_covariates(patient_ids, self.sample_sheet_path)
        outcome = self.metabolite_df[self.outcome_column].values.astype(np.float32)
        return covariates, outcome


CASE_SPECS = {1: Case1Spec, 2: Case2Spec}


class GraphGenerator:
    """
    Generate graphs from metabolite dataframe using embeddings and similarity matrices.
    Outputs edge lists suitable for GNN input.
    """
    
    def __init__(
        self,
        data_path: str,
        use_random_graph: bool = False,
        random_state: int = 42,
        config=None
    ):
        """
        Initialize GraphGenerator.
        
        Args:
            data_path: Path to the parquet file containing metabolite data
            use_random_graph: If True, use random similarity matrix; if False, use embeddings
            random_state: Random seed for reproducibility (used for random similarity matrix)
            config: RAGConfig instance (creates default if None)
        """
        self.data_path = Path(data_path)
        self.use_random_graph = use_random_graph
        self.random_state = random_state
        self.config = config

        print("Loading data...")
        self.df = pd.read_parquet(self.data_path)
        print(f"✓ Loaded {len(self.df)} metabolites")

        # Initialize embedding models only if not using random graph.
        # rag is imported lazily so non-embedding modes need no LLM/RAG stage.
        if not use_random_graph:
            print("\nInitializing embedding models...")
            from rag.config import RAGConfig
            from rag.models import EmbeddingModels
            if self.config is None:
                self.config = RAGConfig()
            self.embedding_models = EmbeddingModels(self.config)
        else:
            print("\nUsing random graph mode (no embeddings needed)")
            self.embedding_models = None
        
        # Storage for embeddings and similarity matrices
        self.embeddings = None
        self.similarity_matrix = None
    
    def generate_embeddings(self, text_column: str = 'generated_answer') -> np.ndarray:
        """
        Generate PubMedBERT embeddings for all metabolites.
        
        Args:
            text_column: Column name containing text to embed
        
        Returns:
            Array of embeddings (n_samples, embedding_dim)
        """
        if self.use_random_graph:
            print("Skipping embedding generation (using random graph mode)")
            return None
        
        print(f"\nGenerating embeddings using PubMedBERT...")
        print(f"Using text from column: '{text_column}'")
        
        if text_column not in self.df.columns:
            raise ValueError(f"Column '{text_column}' not found in dataframe")
        
        embeddings = []
        for idx, text in tqdm(enumerate(self.df[text_column]), total=len(self.df)):
            if pd.isna(text):
                text = ""
            embedding = self.embedding_models.get_bio_embedding(str(text))
            embeddings.append(embedding)
        
        self.embeddings = np.array(embeddings)
        print(f"✓ Generated embeddings with shape: {self.embeddings.shape}")
        
        return self.embeddings
    
    def compute_similarity_matrix(self) -> np.ndarray:
        """
        Compute cosine similarity matrix from embeddings.
        
        Returns:
            Similarity matrix (n_samples, n_samples)
        """
        if self.use_random_graph:
            raise ValueError("Cannot compute embedding-based similarity in random graph mode")
        
        if self.embeddings is None:
            raise ValueError("Embeddings not generated. Call generate_embeddings() first.")
        
        print("\nComputing similarity matrix from embeddings...")
        
        # Compute cosine similarity (dot product of L2-normalized vectors)
        similarity_matrix = np.dot(self.embeddings, self.embeddings.T)
        
        # Set diagonal to 0 (no self-loops)
        np.fill_diagonal(similarity_matrix, 0)
        
        self.similarity_matrix = similarity_matrix
        print(f"Similarity matrix shape: {similarity_matrix.shape}")        
        return similarity_matrix
    
    def generate_random_similarity_matrix(self) -> np.ndarray:
        """
        Generate random similarity matrix (uniform distribution [0, 1]).
        Uses self.random_state for reproducibility.
        
        Returns:
            Random similarity matrix (n_samples, n_samples)
        """
        print(f"\nGenerating random similarity matrix (seed={self.random_state})...")
        np.random.seed(self.random_state)
        
        n = len(self.df)
        random_matrix = np.random.uniform(0, 1, size=(n, n))
        
        # Make symmetric
        random_matrix = (random_matrix + random_matrix.T) / 2
        
        # Set diagonal to 0 (no self-loops)
        np.fill_diagonal(random_matrix, 0)
        
        self.similarity_matrix = random_matrix
        print(f"Random similarity matrix shape: {random_matrix.shape}")        
        return random_matrix
    
    def get_similarity_matrix(self) -> np.ndarray:
        """
        Get the appropriate similarity matrix based on use_random_graph setting.
        
        Returns:
            Similarity matrix (n_samples, n_samples)
        """
        if self.similarity_matrix is not None:
            return self.similarity_matrix
        
        if self.use_random_graph:
            return self.generate_random_similarity_matrix()
        else:
            if self.embeddings is None:
                self.generate_embeddings()
            return self.compute_similarity_matrix()
    
    def generate_edge_list(
        self,
        num_edges: Union[int, str] = 2000,
        method: str = 'topk',
        return_format: str = 'dataframe',
        bidirectional: bool = True,
        include_weight: bool = False,
        membership_path: str = None
    ) -> pd.DataFrame:
        """
        Generate edge list for GNN input.

        Args:
            num_edges: Total number of undirected edges to generate (default: 2000).
                      If bidirectional=True, the final edge count doubles
                      (e.g., 2000 undirected -> 4000 directed edges).
                      For 'pathway'/'reaction' methods this may also be the string
                      'full' to use every possible membership edge.
            method: Edge generation method ('topk', 'mst_topk', 'pathway', 'reaction')
                   - 'topk': Select top-k edges by similarity
                   - 'mst_topk': MST + additional top-k edges
                   - 'pathway'/'reaction': connect nodes sharing a pathway/reaction
                     (requires membership_path; no similarity matrix is used)
            return_format: 'dataframe', 'numpy', or 'list'
            bidirectional: If True, create edges in both directions (i->j and j->i)
                          since similarity matrix is symmetric. Default: True
            include_weight: If True, include edge weights. Default: False
                           (attention models typically don't need explicit weights)
            membership_path: Path to combined_pathways/combined_reactions parquet
                            (only used for 'pathway'/'reaction' methods)

        Returns:
            Edge list with columns: source, target (and optionally weight)
        """
        if method == 'topk':
            similarity_matrix = self.get_similarity_matrix()
            edge_list = self._generate_topk_edges(similarity_matrix, num_edges)
        elif method == 'mst_topk':
            similarity_matrix = self.get_similarity_matrix()
            edge_list = self._generate_mst_topk_edges(similarity_matrix, num_edges)
        elif method == 'correlation':
            # Correlation matrix must be precomputed and stored before calling
            # (e.g. by prepare_gnn_data after building node features).
            if self.similarity_matrix is None:
                raise ValueError(
                    "method='correlation' requires self.similarity_matrix to be "
                    "set first (call _compute_correlation_matrix and assign it)"
                )
            edge_list = self._generate_topk_edges(self.similarity_matrix, num_edges)
        elif method in ('pathway', 'reaction'):
            edge_list = self._generate_membership_edges(membership_path, num_edges)
        else:
            raise ValueError(
                f"Unknown method: {method}. Use 'topk', 'mst_topk', 'pathway', or 'reaction'"
            )
        
        # Create bidirectional edges if requested
        if bidirectional:
            bidirectional_edges = []
            for src, tgt, weight in edge_list:
                bidirectional_edges.append((src, tgt, weight))
                bidirectional_edges.append((tgt, src, weight))  # Reverse direction
            edge_list = bidirectional_edges
            print(f"Created bidirectional edges: {len(edge_list)} total edges")
        
        # Remove weight if not needed
        if not include_weight:
            edge_list = [(src, tgt) for src, tgt, _ in edge_list]
            columns = ['source', 'target']
        else:
            columns = ['source', 'target', 'weight']
        
        # Convert to requested format
        if return_format == 'dataframe':
            return pd.DataFrame(edge_list, columns=columns)
        elif return_format == 'numpy':
            return np.array(edge_list)
        elif return_format == 'list':
            return edge_list
        else:
            raise ValueError(f"Unknown format: {return_format}")
    
    def _generate_topk_edges(
        self, 
        similarity_matrix: np.ndarray, 
        num_edges: int
    ) -> List[Tuple[int, int, float]]:
        """
        Select the top-`num_edges` undirected edges (i < j) by matrix value.

        Args:
            similarity_matrix: symmetric [N, N] similarity/correlation matrix
            num_edges: number of undirected edges to keep

        Returns:
            List of (source, target, weight) tuples, sorted by weight descending.
        """
        if isinstance(num_edges, str):
            raise ValueError(
                f"num_edges='{num_edges}' is not supported for top-k/correlation "
                f"methods; use an integer. 'full' is only valid for pathway/reaction."
            )

        print(f"\nGenerating {num_edges} edges using top-k method...")

        n = similarity_matrix.shape[0]

        all_edges = []
        for i in range(n):
            for j in range(i + 1, n):
                all_edges.append((i, j, similarity_matrix[i, j]))

        all_edges.sort(key=lambda x: x[2], reverse=True)
        return all_edges[:num_edges]
    
    def _generate_mst_topk_edges(
        self, 
        similarity_matrix: np.ndarray, 
        num_edges: int
    ) -> List[Tuple[int, int, float]]:
        """
        Generate edges using MST + additional top-k edges.
        Ensures connectivity first, then adds high-similarity edges.
        
        Args:
            similarity_matrix: Similarity matrix
            num_edges: Total number of undirected edges (including MST edges)
        
        Returns:
            List of (source, target, weight) tuples
        """
        print(f"\nGenerating {num_edges} edges using MST + top-k method...")
        
        n = similarity_matrix.shape[0]
        
        # Convert similarity to distance for MST
        distance_matrix = 1 - similarity_matrix
        
        # Compute MST
        print("  Computing Minimum Spanning Tree...")
        mst = minimum_spanning_tree(distance_matrix)
        mst = mst.toarray()
        
        # Extract MST edges
        edge_list = []
        mst_edges_set = set()
        for i in range(n):
            for j in range(i+1, n):
                if mst[i, j] > 0 or mst[j, i] > 0:
                    weight = similarity_matrix[i, j]
                    edge_list.append((i, j, weight))
                    mst_edges_set.add((i, j))
        
        num_mst_edges = len(edge_list)
        print(f"MST edges: {num_mst_edges}")
        
        # Ensure requested total edges accounts for MST size
        if num_edges < num_mst_edges:
            print(f"  Requested {num_edges} edges but MST needs {num_mst_edges}; using {num_mst_edges}.")
            num_edges = num_mst_edges
        
        # If we need more edges, add top-k non-MST edges
        if num_edges > num_mst_edges:
            num_additional = num_edges - num_mst_edges
            print(f"  Adding {num_additional} additional edges...")
            
            # Get all non-MST edges
            non_mst_edges = []
            for i in range(n):
                for j in range(i+1, n):
                    if (i, j) not in mst_edges_set:
                        weight = similarity_matrix[i, j]
                        non_mst_edges.append((i, j, weight))
            
            # Sort by weight and add top-k
            non_mst_edges.sort(key=lambda x: x[2], reverse=True)
            edge_list.extend(non_mst_edges[:num_additional])
        
        print(f"Generated {len(edge_list)} edges")
        return edge_list

    def _generate_membership_edges(
        self,
        membership_path: str,
        num_edges: Union[int, str]
    ) -> List[Tuple[int, int, float]]:
        """
        Generate edges from pathway/reaction membership (no similarity matrix).

        Two nodes are connected if they co-occur in at least one group
        (pathway or reaction). A node belongs to a group if ANY of its
        kegg/pubchem/hmdb ids is found in that group's id sets. All members
        of a group form a clique. Every edge gets weight 1.0 (binary).

        Args:
            membership_path: Path to combined_pathways/combined_reactions parquet.
                            Each row must have 'kegg_id', 'pubchem_id', 'hmdb_id'
                            columns holding arrays of member compound ids.
            num_edges: 'full' to use all possible edges, or an int to randomly
                       sample that many (seeded by self.random_state). Raises
                       ValueError if the int exceeds the number available.

        Returns:
            List of (source, target, 1.0) tuples (undirected, i < j).
        """
        if membership_path is None:
            raise ValueError("membership_path is required for pathway/reaction methods")

        print(f"\nGenerating membership edges from {membership_path}...")
        group_df = pd.read_parquet(membership_path)
        print(f"  Loaded {len(group_df)} groups (pathways/reactions)")

        # Build normalized id -> [node positional index] lookups per namespace.
        # Node index = positional row in self.df (matches self.df.iloc[node_idx]).
        # namespaces map node column (self.df) -> group column (group_df).
        namespaces = [('kegg', 'kegg_id'), ('pubchem', 'pubchem_id'), ('hmdb', 'hmdb_id')]
        lookups = {ns: {} for ns, _ in namespaces}
        for ns, _group_col in namespaces:
            for node_idx, raw in enumerate(self.df[ns]):
                # A node cell may be a scalar id (case1) or an array/list of
                # alias ids (case2 hmdb, e.g. ['HMDB0028854', 'HMDB28854']).
                # Register the node under every normalized id it carries.
                for val in _iter_ids(raw):
                    key = _normalize_id(val, ns)
                    if key is not None:
                        lookups[ns].setdefault(key, []).append(node_idx)

        # Collect all undirected edges (i < j) from group cliques.
        edge_set = set()
        groups_used = 0
        for _, row in group_df.iterrows():
            members = set()
            for ns, group_col in namespaces:
                arr = row[group_col]
                if arr is None:
                    continue
                for raw in arr:
                    key = _normalize_id(raw, ns)
                    if key is not None and key in lookups[ns]:
                        members.update(lookups[ns][key])
            if len(members) >= 2:
                groups_used += 1
                for i, j in combinations(sorted(members), 2):
                    edge_set.add((i, j))

        all_edges = sorted(edge_set)
        total = len(all_edges)
        print(f"  Groups with >=2 matched nodes: {groups_used}")
        print(f"  Total possible undirected edges: {total}")

        # Select edges
        if isinstance(num_edges, str):
            if num_edges.lower() != 'full':
                raise ValueError(f"num_edges string must be 'full', got '{num_edges}'")
            selected = all_edges
            print(f"  Using all {total} edges ('full')")
        else:
            if num_edges > total:
                raise ValueError(
                    f"requested {num_edges} edges but only {total} available "
                    f"for {membership_path}"
                )
            rng = np.random.RandomState(self.random_state)
            chosen_idx = rng.choice(total, size=num_edges, replace=False)
            selected = [all_edges[k] for k in sorted(chosen_idx)]
            print(f"  Randomly sampled {num_edges}/{total} edges (seed={self.random_state})")

        return [(i, j, 1.0) for (i, j) in selected]

    def _compute_correlation_matrix(
        self,
        node_values: np.ndarray,
        use_abs: bool = True,
        node_groups=None
    ) -> np.ndarray:
        """
        Compute a node-node correlation matrix from per-patient input values.

        The values are flattened so that each (patient, feature) pair is one
        observation: [P, N, F] -> [P*F, N]. Spearman (rank-based) correlation
        is then taken between nodes (columns) -- rank-based rather than linear
        (Pearson) because the underlying values can be zero-inflated / raw.
        Because it is rank-based, the result is invariant to any monotone
        per-node transform (e.g. log, standard-scaling), so raw and preprocessed
        inputs give the same matrix.

        Args:
            node_values: array of shape [num_patients, num_nodes, num_features]
            use_abs: if True, use |corr| so strong negative correlations also
                     count as strong connections.
            node_groups: optional length-N labels (e.g. 'mt' per node). Pairs of
                     nodes sharing a label measure the SAME peak and so correlate
                     trivially (1.0); these are masked to a sentinel -1.0 so they
                     are never picked by top-k selection (|corr| is always >= 0).

        Returns:
            Correlation matrix of shape [num_nodes, num_nodes] with zero diagonal.
        """
        num_patients, num_nodes, num_features = node_values.shape
        print(f"\nComputing Spearman correlation matrix from input values "
              f"([{num_patients}, {num_nodes}, {num_features}] -> "
              f"[{num_patients * num_features}, {num_nodes}])...")

        # Stack each feature plane as additional observations -> [P*F, N]
        X = np.vstack([node_values[:, :, f] for f in range(num_features)])

        # Spearman = Pearson correlation of per-column ranks. Constant columns
        # (e.g. unmatched nodes that stay all-zero) yield NaN -> set to 0.
        corr, _ = spearmanr(X)
        corr = np.nan_to_num(np.asarray(corr), nan=0.0)

        # spearmanr returns a scalar (not a matrix) when there are only 2 columns.
        if corr.ndim == 0:
            corr = np.array([[1.0, float(corr)], [float(corr), 1.0]])

        if use_abs:
            corr = np.abs(corr)

        # Mask same-group (same-mt) node pairs so they are excluded from top-k.
        if node_groups is not None:
            groups = np.asarray(node_groups, dtype=object)
            same = groups[:, None] == groups[None, :]
            corr[same] = -1.0
            n_masked = int(np.triu(same, k=1).sum())
            print(f"  Masked {n_masked} same-group (same-mt) node pairs")

        np.fill_diagonal(corr, 0.0)

        print(f"  Correlation matrix shape: {corr.shape}")
        return corr

    def create_graph_mst_plus_topk(
        self,
        similarity_matrix: np.ndarray,
        num_additional_edges: int = 100,
        use_random: bool = False
    ) -> nx.Graph:
        """
        Method 1: Create graph using MST + top-k additional edges.
        
        First connects all nodes using Minimum Spanning Tree, then adds
        additional edges based on highest similarity scores.
        
        Args:
            similarity_matrix: Similarity matrix to use
            num_additional_edges: Number of additional edges to add after MST
            use_random: Whether using random similarity (for labeling)
        
        Returns:
            NetworkX graph
        """
        method_type = "Random" if use_random else "Real"
        print(f"\n{'='*60}")
        print(f"Method 1{'b' if use_random else 'a'}: MST + Top-K Edges ({method_type} Similarity)")
        print(f"{'='*60}")
        
        n = similarity_matrix.shape[0]
        
        # Convert similarity to distance (1 - similarity) for MST
        distance_matrix = 1 - similarity_matrix
        
        # Compute MST using distance
        print("Computing Minimum Spanning Tree...")
        mst = minimum_spanning_tree(distance_matrix)
        mst = mst.toarray()
        
        # Create graph from MST
        G = nx.Graph()
        
        # Add nodes with attributes from dataframe
        for idx in range(n):
            node_attrs = self.df.iloc[idx].to_dict()
            G.add_node(idx, **node_attrs)
        
        # Add MST edges
        mst_edges = []
        for i in range(n):
            for j in range(i+1, n):
                if mst[i, j] > 0 or mst[j, i] > 0:
                    weight = similarity_matrix[i, j]
                    G.add_edge(i, j, weight=weight, edge_type='mst')
                    mst_edges.append((i, j, weight))
        
        print(f"MST edges added: {len(mst_edges)}")
        
        # Get all non-MST edges sorted by similarity
        all_edges = []
        for i in range(n):
            for j in range(i+1, n):
                if not G.has_edge(i, j):
                    weight = similarity_matrix[i, j]
                    all_edges.append((i, j, weight))
        
        # Sort by weight (descending)
        all_edges.sort(key=lambda x: x[2], reverse=True)
        
        # Add top-k additional edges
        additional_edges = all_edges[:num_additional_edges]
        for i, j, weight in additional_edges:
            G.add_edge(i, j, weight=weight, edge_type='topk')
        
        print(f"Additional top-k edges added: {len(additional_edges)}")
        print(f"Total nodes: {G.number_of_nodes()}")
        print(f"Total edges: {G.number_of_edges()}")
        
        # Compute graph statistics
        self._print_graph_stats(G)
        
        return G
    
    def create_graph_topk_direct(
        self,
        similarity_matrix: np.ndarray,
        num_edges: int = 200,
        use_random: bool = False
    ) -> nx.Graph:
        """
        Method 2: Create graph by directly selecting top-k edges.
        
        Selects edges based on highest similarity scores without
        ensuring connectivity.
        
        Args:
            similarity_matrix: Similarity matrix to use
            num_edges: Number of edges to select
            use_random: Whether using random similarity (for labeling)
        
        Returns:
            NetworkX graph
        """
        method_type = "Random" if use_random else "Real"
        print(f"\n{'='*60}")
        print(f"Method 2{'b' if use_random else 'a'}: Direct Top-K Edges ({method_type} Similarity)")
        print(f"{'='*60}")
        
        n = similarity_matrix.shape[0]
        
        # Create graph
        G = nx.Graph()
        
        # Add nodes with attributes from dataframe
        for idx in range(n):
            node_attrs = self.df.iloc[idx].to_dict()
            G.add_node(idx, **node_attrs)
        
        # Get all possible edges with weights
        all_edges = []
        for i in range(n):
            for j in range(i+1, n):
                weight = similarity_matrix[i, j]
                all_edges.append((i, j, weight))
        
        # Sort by weight (descending)
        all_edges.sort(key=lambda x: x[2], reverse=True)
        
        # Add top-k edges
        top_edges = all_edges[:num_edges]
        for i, j, weight in top_edges:
            G.add_edge(i, j, weight=weight, edge_type='topk')
        
        print(f"Top-k edges added: {len(top_edges)}")
        print(f"Total nodes: {G.number_of_nodes()}")
        print(f"Total edges: {G.number_of_edges()}")
        
        # Compute graph statistics
        self._print_graph_stats(G)
        
        return G
    
    def _print_graph_stats(self, G: nx.Graph):
        """Print statistics about the graph."""
        print("\nGraph Statistics:")
        
        # Basic stats
        density = nx.density(G)
        print(f"  Density: {density:.4f}")
        
        # Check if connected
        is_connected = nx.is_connected(G)
        print(f"  Connected: {is_connected}")
        
        if not is_connected:
            components = list(nx.connected_components(G))
            print(f"  Number of components: {len(components)}")
            print(f"  Largest component size: {len(max(components, key=len))}")
        
        # Degree statistics
        degrees = [d for n, d in G.degree()]
        print(f"  Average degree: {np.mean(degrees):.2f}")
        print(f"  Min degree: {np.min(degrees)}")
        print(f"  Max degree: {np.max(degrees)}")
        
        # Edge weight statistics
        if G.number_of_edges() > 0:
            weights = [data['weight'] for u, v, data in G.edges(data=True)]
            print(f"  Average edge weight: {np.mean(weights):.4f}")
            print(f"  Min edge weight: {np.min(weights):.4f}")
            print(f"  Max edge weight: {np.max(weights):.4f}")
    
    
    def save_edge_list(
        self, 
        edge_list: pd.DataFrame, 
        save_path: str,
        include_node_features: bool = False
    ):
        """
        Save edge list to file for GNN input.
        
        Args:
            edge_list: DataFrame with columns: source, target, weight
            save_path: Path to save edge list
            include_node_features: If True, also save node features
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save edge list
        if save_path.suffix == '.csv':
            edge_list.to_csv(save_path, index=False)
        elif save_path.suffix == '.parquet':
            edge_list.to_parquet(save_path, index=False)
        elif save_path.suffix == '.npy':
            np.save(save_path, edge_list.values)
        elif save_path.suffix == '.txt':
            # Save as space-separated for PyTorch Geometric
            edge_list.to_csv(save_path, sep=' ', index=False, header=False)
        else:
            raise ValueError(f"Unsupported format: {save_path.suffix}")
        
        print(f"✓ Saved edge list to: {save_path}")
        
        # Optionally save node features
        if include_node_features:
            node_features_path = save_path.parent / f"{save_path.stem}_node_features{save_path.suffix}"
            if save_path.suffix == '.csv':
                self.df.to_csv(node_features_path, index=False)
            elif save_path.suffix == '.parquet':
                self.df.to_parquet(node_features_path, index=False)
            print(f"✓ Saved node features to: {node_features_path}")
    
    def save_graph(self, G: nx.Graph, save_path: str):
        """
        Save graph to file.
        
        Args:
            G: NetworkX graph
            save_path: Path to save graph
        """
        save_path = Path(save_path)
        
        if save_path.suffix == '.gml':
            # Remove non-serializable attributes for GML
            G_copy = G.copy()
            for node in G_copy.nodes():
                G_copy.nodes[node].clear()
            nx.write_gml(G_copy, save_path)
        elif save_path.suffix == '.graphml':
            # Remove non-serializable attributes for GraphML
            G_copy = G.copy()
            for node in G_copy.nodes():
                G_copy.nodes[node].clear()
            nx.write_graphml(G_copy, save_path)
        elif save_path.suffix == '.gpickle':
            nx.write_gpickle(G, save_path)
        else:
            raise ValueError(f"Unsupported file format: {save_path.suffix}")
        
        print(f"✓ Saved graph to: {save_path}")
    
    def generate_all_edge_lists(
        self,
        num_edges_list: List[int] = None,
        methods: List[str] = None,
        output_dir: str = "graph_data",
        save_format: str = 'csv',
        include_node_features: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """
        Generate edge lists for GNN input with different configurations.
        
        Args:
            num_edges_list: List of edge counts to generate (default: [200, 500, 1000])
            methods: List of methods to use (default: ['topk', 'mst_topk'])
            output_dir: Directory to save edge lists
            save_format: Format to save ('csv', 'parquet', 'txt', 'npy')
            include_node_features: Whether to save node features
        
        Returns:
            Dictionary of edge lists
        """
        if num_edges_list is None:
            num_edges_list = [2000]
        
        if methods is None:
            methods = ['topk', 'mst_topk']
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
        
        # Initialize similarity matrix
        similarity_matrix = self.get_similarity_matrix()
        
        # Generate edge lists
        edge_lists = {}
        graph_type = "random" if self.use_random_graph else "embedding"
        
        print(f"\n{'='*60}")
        print(f"Generating Edge Lists (Graph Type: {graph_type})")
        print(f"{'='*60}")
        
        for method in methods:
            for num_edges in num_edges_list:
                key = f"{method}_{num_edges}edges"
                
                # Generate edge list
                edge_list = self.generate_edge_list(
                    num_edges=num_edges,
                    method=method,
                    return_format='dataframe'
                )
                
                edge_lists[key] = edge_list
                
                # Save edge list
                filename = f"edges_{graph_type}_{key}.{save_format}"
                self.save_edge_list(
                    edge_list, 
                    output_path / filename,
                    include_node_features=False  # Save node features separately
                )
        
        # Save node features once (shared across all edge lists)
        if include_node_features:
            node_features_file = f"node_features.{save_format}"
            if save_format == 'csv':
                self.df.to_csv(output_path / node_features_file, index=False)
            elif save_format == 'parquet':
                self.df.to_parquet(output_path / node_features_file, index=False)
            print(f"✓ Saved node features to: {output_path / node_features_file}")
        
        # Save metadata
        metadata = {
            'graph_type': graph_type,
            'random_state': self.random_state if self.use_random_graph else None,
            'num_nodes': len(self.df),
            'edge_configurations': {
                key: {'method': key.split('_')[0], 'num_edges': int(key.split('_')[1].replace('edges', ''))}
                for key in edge_lists.keys()
            }
        }
        
        with open(output_path / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"✓ Saved metadata to: {output_path / 'metadata.json'}")
        
        # Print summary
        print(f"\n{'='*60}")
        print("Edge List Generation Complete")
        print(f"{'='*60}")
        print(f"Output directory: {output_path.absolute()}")
        print(f"Number of nodes: {len(self.df)}")
        print(f"Graph type: {graph_type}")
        if self.use_random_graph:
            print(f"Random state: {self.random_state}")
        print(f"\nGenerated {len(edge_lists)} edge list configurations:")
        for key, edge_list in edge_lists.items():
            print(f"  {key}: {len(edge_list)} edges")
        print(f"{'='*60}\n")
        
        return edge_lists

    def prepare_gnn_data(
        self,
        spec: CaseSpec,
        num_edges: Union[int, str] = 2000,
        method: str = 'topk',
        output_dir: Optional[str] = None,
        device: str = 'cpu',
        membership_path: str = None
    ) -> Dict[str, torch.Tensor]:
        """
        Prepare all inputs for GNN training, for whichever case `spec` describes.

        The case-specific pieces (source loading, node feature assembly,
        covariates/outcome) come from `spec`; edge generation, saving and
        metadata are shared. See Case1Spec / Case2Spec.

        Args:
            spec: CaseSpec instance (Case1Spec or Case2Spec).
            num_edges: Number of undirected edges, or 'full' for membership methods.
            method: 'topk' | 'mst_topk' | 'pathway' | 'reaction' | 'correlation'.
            output_dir: Directory to save outputs (skipped if None).
            device: Device for torch tensors.
            membership_path: Required for 'pathway' / 'reaction'.

        Returns:
            Dict with 'edge_index', 'node_input', 'covariates', 'outcome',
            'patient_ids', 'mt_to_nodes'.
        """
        if method in ('pathway', 'reaction', 'correlation'):
            graph_type = method
        else:
            graph_type = "Random" if self.use_random_graph else "Embedding-based"
        print("\n" + "="*60)
        print(f"Preparing GNN Inputs - {spec.name} ({graph_type}, {method})")
        print("="*60)

        # =====================================================================
        # Step 1: Load the case's source tables
        # =====================================================================
        print(f"\n[Step 1] Loading {spec.name} source data...")
        spec.load()

        # =====================================================================
        # Step 2: Generate bidirectional edge list
        # =====================================================================
        # For 'correlation', edges depend on node input values, so edge
        # generation is deferred until after Step 3 (node features built).
        edge_index = None
        if method != 'correlation':
            print("\n[Step 2] Generating edge list...")
            edge_index = self._build_edge_index(
                num_edges=num_edges,
                method=method,
                membership_path=membership_path,
                device=device
            )
        else:
            print("\n[Step 2] Deferring edge list (correlation needs node values)...")

        # =====================================================================
        # Step 3: Match node features by 'mt' column (per patient)
        # =====================================================================
        print("\n[Step 3] Matching node features by 'mt' column...")

        num_nodes = len(self.df)

        mt_to_nodes = {}
        for node_idx in range(num_nodes):
            mt_val = self.df.iloc[node_idx]['mt']
            if mt_val not in mt_to_nodes:
                mt_to_nodes[mt_val] = []
            mt_to_nodes[mt_val].append(node_idx)

        print(f"  Total nodes (metabolites): {num_nodes}")
        print(f"  Unique mt values: {len(mt_to_nodes)}")

        node_input_all, patient_ids = spec.build_node_features(
            self.df, mt_to_nodes, num_nodes
        )
        num_patients = len(patient_ids)

        node_input = torch.tensor(node_input_all, dtype=torch.float32, device=device)
        print(f"  ✓ Node input shape: {node_input.shape} "
              f"([num_patients, num_nodes, {len(spec.node_input_features)}] "
              f"= {', '.join(spec.node_input_features)})")

        # =====================================================================
        # Step 3b: Build correlation edges (deferred from Step 2)
        # =====================================================================
        if method == 'correlation':
            print("\n[Step 3b] Building correlation edges from node input values...")
            self.similarity_matrix = self._compute_correlation_matrix(
                node_input_all, use_abs=True, node_groups=self.df['mt'].values
            )
            edge_index = self._build_edge_index(
                num_edges=num_edges,
                method='correlation',
                membership_path=None,
                device=device
            )

        # =====================================================================
        # Step 4: Prepare covariates and outcome (matching patient order)
        # =====================================================================
        print("\n[Step 4] Preparing covariates and outcome...")

        covariates_np, outcome_np = spec.build_covariates_outcome(patient_ids)

        covariates = torch.tensor(covariates_np, dtype=torch.float32, device=device)
        print(f"  ✓ Covariates shape: {covariates.shape}")
        print(f"    Columns: {spec.covariate_columns}")

        outcome = torch.tensor(outcome_np, dtype=torch.float32, device=device)
        print(f"  ✓ Outcome shape: {outcome.shape}")
        print(f"  ✓ Patient order matches across node features, covariates, and outcomes")

        # =====================================================================
        # Step 5: Optionally save outputs
        # =====================================================================
        if output_dir is not None:
            print(f"\n[Step 5] Saving outputs to {output_dir}...")
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            torch.save(edge_index, output_path / 'edge_index.pt')
            torch.save(node_input, output_path / 'node_input.pt')
            torch.save(covariates, output_path / 'covariates.pt')
            torch.save(outcome, output_path / 'outcome.pt')

            np.save(output_path / 'mt_to_nodes.npy', mt_to_nodes)
            np.save(output_path / 'patient_ids.npy', patient_ids)

            if method in ('pathway', 'reaction', 'correlation'):
                meta_graph_type = method
            else:
                meta_graph_type = 'random' if self.use_random_graph else 'embedding'
            metadata = {
                'case_version': spec.name,
                'graph_type': meta_graph_type,
                'method': method,
                'num_edges_undirected': num_edges,
                'num_edges_bidirectional': edge_index.shape[1],
                'num_nodes': num_nodes,
                'num_patients': num_patients,
                'random_state': self.random_state,
                'node_input_features': spec.node_input_features,
                'covariate_columns': spec.covariate_columns,
            }
            with open(output_path / 'metadata.json', 'w') as f:
                json.dump(metadata, f, indent=2)

            print(f"  ✓ Saved all tensors and metadata to {output_path}")

        # =====================================================================
        # Summary
        # =====================================================================
        print("\n" + "="*60)
        print(f"GNN Input Preparation Complete ({spec.name})")
        print("="*60)
        print(f"  Graph type: {graph_type}")
        print(f"  Method: {method}")
        print(f"  Nodes: {num_nodes}")
        print(f"  Patients: {num_patients}")
        print(f"  Edges: {edge_index.shape[1]} (bidirectional)")
        print(f"  Node input shape: {node_input.shape}")
        print(f"  Covariate features: {covariates.shape[1]} ({', '.join(spec.covariate_columns)})")
        print(f"  Patients with outcome: {outcome.shape[0]}")
        print("="*60 + "\n")

        return {
            'edge_index': edge_index,
            'node_input': node_input,
            'covariates': covariates,
            'outcome': outcome,
            'patient_ids': patient_ids,
            'mt_to_nodes': mt_to_nodes
        }

    def _build_edge_index(
        self,
        num_edges: Union[int, str],
        method: str,
        membership_path: Optional[str],
        device: str
    ) -> torch.Tensor:
        """Generate a bidirectional edge list and return it as an edge_index tensor.

        Similarity weights drive top-k selection inside generate_edge_list, but the
        weights themselves are not saved: no downstream consumer loads them. The
        range is printed here as a generation-time sanity check.
        """
        edge_df = self.generate_edge_list(
            num_edges=num_edges,
            method=method,
            return_format='dataframe',
            bidirectional=True,
            include_weight=True,
            membership_path=membership_path
        )

        edge_index = torch.tensor(
            [edge_df['source'].values, edge_df['target'].values],
            dtype=torch.long,
            device=device
        )
        print(f"  ✓ Edge index shape: {edge_index.shape}")
        print(f"    Weight range: [{edge_df['weight'].min():.4f}, {edge_df['weight'].max():.4f}]")
        return edge_index
