"""
Database retrieval module for metabolites, reactions, and pathways.

This module handles all Qdrant database operations including:
- Finding metabolites by ID
- Retrieving metabolites from reactions
- Retrieving metabolites from pathways
- Finding similar metabolites
"""

import numpy as np
from typing import Optional, List, Dict, Set
from qdrant_client import QdrantClient, models
from qdrant_client.models import Filter, FieldCondition, MatchAny, MatchValue

from .config import RAGConfig
from .models import EmbeddingModels


# =============================================================================
# Helper Functions
# =============================================================================

def _build_id_filter_conditions(payload: Dict) -> List:
    """
    Build Qdrant filter conditions from metabolite payload.

    Creates FieldCondition objects for kegg_id, hmdb_id, and pubchem_id
    to be used in Qdrant queries.

    Args:
        payload: Metabolite payload dict with ID fields

    Returns:
        List of FieldCondition objects
    """
    conditions = []

    kegg_id = payload.get('kegg_id')
    hmdb_id = payload.get('hmdb_id')
    pubchem_id = payload.get('pubchem_id')

    if kegg_id:
        if isinstance(kegg_id, list):
            conditions.append(FieldCondition(key="kegg_id", match=MatchAny(any=kegg_id)))
        else:
            conditions.append(FieldCondition(key="kegg_id", match=MatchValue(value=kegg_id)))

    if hmdb_id:
        if isinstance(hmdb_id, list):
            conditions.append(FieldCondition(key="hmdb_id", match=MatchAny(any=hmdb_id)))
        else:
            conditions.append(FieldCondition(key="hmdb_id", match=MatchValue(value=hmdb_id)))

    if pubchem_id:
        if isinstance(pubchem_id, list):
            conditions.append(FieldCondition(key="pubchem_id", match=MatchAny(any=pubchem_id)))
        else:
            conditions.append(FieldCondition(key="pubchem_id", match=MatchValue(value=pubchem_id)))

    return conditions


def _merge_bio_chem_scores(bio_results, chem_results) -> Dict:
    """
    Merge bio and chem search results into candidate_scores dict.

    Combines results from bio and chem embedding searches, handling
    cases where a candidate appears in only one or both result sets.

    Args:
        bio_results: List of bio embedding search results
        chem_results: List of chem embedding search results

    Returns:
        Dict mapping point_id to {bio_score, chem_score, payload}
    """
    candidate_scores = {}

    for result in bio_results:
        candidate_scores[result.id] = {
            'bio_score': result.score,
            'chem_score': 0.0,
            'payload': result.payload
        }

    for result in chem_results:
        if result.id in candidate_scores:
            candidate_scores[result.id]['chem_score'] = result.score
        else:
            candidate_scores[result.id] = {
                'bio_score': 0.0,
                'chem_score': result.score,
                'payload': result.payload
            }

    return candidate_scores


def _compute_weighted_similarity(
    bio_score: float,
    chem_score: float,
    bio_weight: float,
    chem_weight: float
) -> float:
    """
    Compute weighted similarity score from bio and chem scores.

    If only bio score is available (chem_score == 0), uses bio_weight = 1.0
    to normalize the score.

    Args:
        bio_score: Biological similarity score
        chem_score: Chemical similarity score
        bio_weight: Weight for biological similarity
        chem_weight: Weight for chemical similarity

    Returns:
        Combined weighted similarity score
    """
    if chem_score == 0.0 and bio_score > 0.0:
        return bio_score * 1.0
    return (bio_score * bio_weight) + (chem_score * chem_weight)


def _extract_names_from_text(text: str) -> Set[str]:
    """
    Extract metabolite names from text for deduplication.

    Parses KEGG Name, HMDB Name, and PubChem Name fields and returns
    a set of lowercase names for comparison.

    Args:
        text: Metabolite text containing name fields

    Returns:
        Set of lowercase name strings
    """
    names = set()
    for line in text.strip().split('\n'):
        line = line.strip()
        if line.startswith('KEGG Name:'):
            # KEGG names are semicolon-separated
            raw = line[len('KEGG Name:'):].strip()
            for name in raw.split(';'):
                name = name.strip()
                if name:
                    names.add(name.lower())
        elif line.startswith('HMDB Name:'):
            name = line[len('HMDB Name:'):].strip()
            if name:
                names.add(name.lower())
        elif line.startswith('PubChem Name:'):
            name = line[len('PubChem Name:'):].strip()
            if name:
                names.add(name.lower())
    return names


# =============================================================================
# Main Retriever Class
# =============================================================================

class MetaboliteRetriever:
    """
    Retriever class for metabolite-related database operations.
    
    Handles finding metabolites, reactions, and pathways from Qdrant.
    
    Attributes:
        config: RAGConfig instance
        client: QdrantClient instance
        embedding_models: EmbeddingModels instance
    """
    
    def __init__(
        self,
        config: RAGConfig,
        client: QdrantClient,
        embedding_models: EmbeddingModels
    ):
        """
        Initialize MetaboliteRetriever.
        
        Args:
            config: RAGConfig instance
            client: Qdrant client instance
            embedding_models: EmbeddingModels instance
        """
        self.config = config
        self.client = client
        self.embedding_models = embedding_models
    
    def find_metabolite_by_ids(
        self,
        kegg_id: Optional[str] = None,
        hmdb_id: Optional[str] = None,
        pubchem_id: Optional[str] = None
    ) -> Optional[Dict]:
        """
        Find metabolite in biochemical_compounds collection using provided IDs.
        
        Args:
            kegg_id: KEGG compound ID
            hmdb_id: HMDB ID
            pubchem_id: PubChem CID
        
        Returns:
            Metabolite dict with id, payload, and text, or None if not found
        """
        collection_name = "biochemical_compounds"
        
        # Build filter conditions
        conditions = []
        
        if kegg_id:
            conditions.append(
                FieldCondition(key="kegg_id", match=MatchValue(value=kegg_id))
            )
        
        if hmdb_id:
            conditions.append(
                FieldCondition(key="hmdb_id", match=MatchValue(value=hmdb_id))
            )
        
        if pubchem_id:
            conditions.append(
                FieldCondition(key="pubchem_id", match=MatchValue(value=pubchem_id))
            )
        
        if not conditions:
            return None
        
        # Search with filter (try each condition)
        try:
            for condition in conditions:
                results = self.client.scroll(
                    collection_name=collection_name,
                    scroll_filter=Filter(must=[condition]),
                    limit=1,
                    with_payload=True,
                    with_vectors=False
                )
                
                if results[0]:  # If we found a match
                    point = results[0][0]
                    return {
                        'id': point.id,
                        'payload': point.payload,
                        'text': point.payload.get('text', ''),
                    }
            
            return None

        except Exception as e:
            return None

    def find_metabolites_batch(self, kegg_ids: List[str]) -> Dict[str, Dict]:
        """
        Batch lookup multiple kegg_ids in a single scroll.

        Args:
            kegg_ids: List of KEGG compound IDs

        Returns:
            Dict mapping kegg_id to metabolite dict {id, payload, text}
        """
        if not kegg_ids:
            return {}

        collection_name = "biochemical_compounds"

        try:
            results = self.client.scroll(
                collection_name=collection_name,
                scroll_filter=Filter(must=[
                    FieldCondition(key="kegg_id", match=MatchAny(any=kegg_ids))
                ]),
                limit=len(kegg_ids),
                with_payload=True,
                with_vectors=False
            )

            return {
                p.payload['kegg_id']: {
                    'id': p.id,
                    'payload': p.payload,
                    'text': p.payload.get('text', '')
                }
                for p in results[0]
            }
        except Exception as e:
            print(f"Error in find_metabolites_batch: {e}")
            return {}

    def get_metabolites_from_reactions(
        self,
        input_metabolite: Dict,
        excluded_metabolite_ids: Set[str],
        input_bio_emb: Optional[np.ndarray] = None,
        input_chem_emb: Optional[np.ndarray] = None,
        bio_weight: Optional[float] = None,
        chem_weight: Optional[float] = None,
        max_metabolites: Optional[int] = None,
        duplicate_threshold: Optional[float] = None
    ) -> List[Dict]:
        """
        Get relevant metabolites from reactions (Step 2).

        Args:
            input_metabolite: Input metabolite dict from Step 1
            excluded_metabolite_ids: Set of metabolite IDs to exclude (will be updated)
            input_bio_emb: Precomputed bio embedding (optional, computed if None)
            input_chem_emb: Precomputed chem embedding (optional, computed if None)
            bio_weight: Weight for biological similarity
            chem_weight: Weight for chemical similarity
            duplicate_threshold: Skip metabolites above this similarity
            max_metabolites: Maximum number of metabolites to select

        Returns:
            List of metabolite dicts with descriptions
        """
        # Use defaults from config if not provided
        if bio_weight is None:
            bio_weight = self.config.bio_weight
        if chem_weight is None:
            chem_weight = self.config.chem_weight
        if max_metabolites is None:
            max_metabolites = self.config.max_reaction_metabolites
        if duplicate_threshold is None:
            duplicate_threshold = self.config.duplicate_similarity_threshold
        
        collection_name = "reactions"

        # Build conditions to find reactions containing this metabolite
        conditions = _build_id_filter_conditions(input_metabolite['payload'])
        if not conditions:
            return []

        # Find all reactions containing the input metabolite
        search_filter = Filter(should=conditions)
        
        reactions = []
        offset = None
        while True:
            result = self.client.scroll(
                collection_name=collection_name,
                scroll_filter=search_filter,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            
            if not result[0]:
                break
            
            reactions.extend(result[0])
            offset = result[1]
            
            if offset is None:
                break
        
        # Collect all unique metabolite IDs from these reactions
        candidate_metabolites = {}
        
        for reaction in reactions:
            reaction_text = reaction.payload.get('text', '')
            reaction_id = reaction.payload.get('reaction_id', 'Unknown')
            
            for id_type in ['kegg_id', 'hmdb_id', 'pubchem_id']:
                ids = reaction.payload.get(id_type)
                if ids:
                    id_list = ids if isinstance(ids, list) else [ids]
                    for met_id in id_list:
                        if met_id not in excluded_metabolite_ids:
                            if met_id not in candidate_metabolites:
                                candidate_metabolites[met_id] = {
                                    'reaction_texts': [],
                                    'ids': {id_type: met_id}
                                }
                            else:
                                candidate_metabolites[met_id]['ids'][id_type] = met_id
                            
                            candidate_metabolites[met_id]['reaction_texts'].append(
                                f"{reaction_text}"
                            )
        
        if len(candidate_metabolites) == 0:
            return []
        
        # Group candidate IDs by type
        hmdb_ids = [mid for mid in candidate_metabolites.keys() if mid.startswith('HMDB')]
        kegg_ids = [mid for mid in candidate_metabolites.keys() if mid.startswith('C')]
        pubchem_ids = [mid for mid in candidate_metabolites.keys() 
                       if not mid.startswith('HMDB') and not mid.startswith('C')]
        
        # Build filter conditions
        filter_conditions = []
        if hmdb_ids:
            filter_conditions.append(FieldCondition(key="hmdb_id", match=MatchAny(any=hmdb_ids)))
        if kegg_ids:
            filter_conditions.append(FieldCondition(key="kegg_id", match=MatchAny(any=kegg_ids)))
        if pubchem_ids:
            filter_conditions.append(FieldCondition(key="pubchem_id", match=MatchAny(any=pubchem_ids)))
        
        if not filter_conditions:
            return []
        
        candidate_filter = Filter(should=filter_conditions)

        # Use precomputed embeddings if provided, else compute
        input_text = input_metabolite['text']
        if input_bio_emb is not None:
            query_bio = input_bio_emb
        else:
            query_bio = self.embedding_models.get_bio_embedding(input_text)

        if input_chem_emb is not None:
            query_chem = input_chem_emb
            has_input_chem = True
        else:
            try:
                query_chem = self.embedding_models.get_chem_embedding(input_text)
                has_input_chem = True
            except Exception as e:
                query_chem = None
                has_input_chem = False

        # Query using batch (bio + chem in single request)
        query_limit = len(candidate_metabolites)
        if has_input_chem:
            responses = self.client.query_batch_points(
                collection_name="biochemical_compounds",
                requests=[
                    models.QueryRequest(
                        query=query_bio.tolist(),
                        using="bio",
                        filter=candidate_filter,
                        limit=query_limit,
                        with_payload=True
                    ),
                    models.QueryRequest(
                        query=query_chem.tolist(),
                        using="chem",
                        filter=candidate_filter,
                        limit=query_limit,
                        with_payload=True
                    ),
                ],
            )
            bio_results = responses[0].points
            chem_results = responses[1].points
        else:
            # Only bio query
            bio_results = self.client.query_points(
                collection_name="biochemical_compounds",
                query=query_bio.tolist(),
                using="bio",
                query_filter=candidate_filter,
                limit=query_limit,
                with_payload=True
            ).points
            chem_results = []

        if not bio_results and not chem_results:
            return []

        # Combine scores
        candidate_scores = _merge_bio_chem_scores(bio_results, chem_results)

        # Build metabolite_data with combined scores, deduplicating by names
        metabolite_data = []
        skipped_duplicates = 0
        # Initialize with input metabolite names to prevent duplicates
        input_text = input_metabolite.get('text', '')
        seen_names = _extract_names_from_text(input_text)

        for point_id, scores in candidate_scores.items():
            payload = scores['payload']
            similarity = _compute_weighted_similarity(
                scores['bio_score'], scores['chem_score'], bio_weight, chem_weight
            )

            if similarity >= duplicate_threshold:
                skipped_duplicates += 1
                continue

            met_text = payload.get('text', '').strip()
            met_names = _extract_names_from_text(met_text)

            # Skip if any name overlaps with already seen names
            if met_names & seen_names:
                skipped_duplicates += 1
                continue

            seen_names.update(met_names)
            
            # Find reaction_texts for this metabolite
            reaction_texts_set = set()
            for id_type in ['kegg_id', 'hmdb_id', 'pubchem_id']:
                ids = payload.get(id_type)
                if ids:
                    id_list = ids if isinstance(ids, list) else [ids]
                    for met_id in id_list:
                        if met_id in candidate_metabolites:
                            reaction_texts_set.update(candidate_metabolites[met_id]['reaction_texts'])
            reaction_texts = list(reaction_texts_set)[:self.config.max_reactions_per_metabolite]

            metabolite_data.append({
                'metabolite_id': point_id,
                'metabolite_text': met_text,
                'reaction_texts': reaction_texts,
                'similarity': similarity,
                'payload': payload
            })
        
        # Helper function to update excluded_ids
        def update_excluded_ids(selected_metabolites):
            for met_data in selected_metabolites:
                payload = met_data.get('payload', {})
                for id_type in ['kegg_id', 'hmdb_id', 'pubchem_id']:
                    ids = payload.get(id_type)
                    if ids:
                        id_list = ids if isinstance(ids, list) else [ids]
                        excluded_metabolite_ids.update(id_list)
        
        # If within limit, return all
        if len(metabolite_data) <= max_metabolites:
            update_excluded_ids(metabolite_data)
            return metabolite_data

        # Sort by similarity and select top N
        metabolite_data.sort(key=lambda x: x['similarity'], reverse=True)
        selected = metabolite_data[:max_metabolites]
        
        update_excluded_ids(selected)
        return selected
    
    def get_metabolites_from_pathways(
        self,
        input_metabolite: Dict,
        excluded_metabolite_ids: Set[str],
        input_bio_emb: Optional[np.ndarray] = None,
        input_chem_emb: Optional[np.ndarray] = None,
        bio_weight: Optional[float] = None,
        chem_weight: Optional[float] = None,
        max_pathways: Optional[int] = None,
        metabolites_per_pathway: Optional[int] = None,
        duplicate_threshold: Optional[float] = None
    ) -> List[Dict]:
        """
        Get relevant metabolites from pathways (Step 3).

        Args:
            input_metabolite: Input metabolite dict from Step 1
            excluded_metabolite_ids: Set of metabolite IDs to exclude
            input_bio_emb: Precomputed bio embedding (optional, computed if None)
            input_chem_emb: Precomputed chem embedding (optional, computed if None)
            bio_weight: Weight for biological similarity
            duplicate_threshold: Skip metabolites above this similarity
            chem_weight: Weight for chemical similarity
            max_pathways: Maximum number of pathways to select
            metabolites_per_pathway: Metabolites to select per pathway

        Returns:
            List of dicts with metabolite and pathway descriptions
        """
        # Use defaults from config if not provided
        if bio_weight is None:
            bio_weight = self.config.bio_weight
        if chem_weight is None:
            chem_weight = self.config.chem_weight
        if max_pathways is None:
            max_pathways = self.config.max_pathways
        if metabolites_per_pathway is None:
            metabolites_per_pathway = self.config.metabolites_per_pathway
        if duplicate_threshold is None:
            duplicate_threshold = self.config.duplicate_similarity_threshold
        
        collection_name = "pathways"

        # Build conditions to find pathways containing this metabolite
        conditions = _build_id_filter_conditions(input_metabolite['payload'])
        if not conditions:
            return []

        # Find all pathways containing the input metabolite
        search_filter = Filter(should=conditions)
        
        pathways = []
        offset = None
        while True:
            result = self.client.scroll(
                collection_name=collection_name,
                scroll_filter=search_filter,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            
            if not result[0]:
                break
            
            pathways.extend(result[0])
            offset = result[1]
            
            if offset is None:
                break

        if len(pathways) == 0:
            return []

        # Prepare input embedding for pathway selection and metabolite queries
        input_text = input_metabolite['text']
        if input_bio_emb is not None:
            query_bio = input_bio_emb
        else:
            query_bio = self.embedding_models.get_bio_embedding(input_text)

        if input_chem_emb is not None:
            query_chem = input_chem_emb
            has_input_chem = True
        else:
            try:
                query_chem = self.embedding_models.get_chem_embedding(input_text)
                has_input_chem = True
            except Exception as e:
                query_chem = None
                has_input_chem = False

        # If more pathways than limit, use RAG to select top N
        if len(pathways) > max_pathways:
            pathway_scores = []
            for pathway in pathways:
                pathway_text = pathway.payload.get('text', '')
                pathway_bio_emb = self.embedding_models.get_bio_embedding(pathway_text)
                similarity = np.dot(query_bio, pathway_bio_emb)
                pathway_scores.append({
                    'pathway': pathway,
                    'similarity': similarity
                })

            pathway_scores.sort(key=lambda x: x['similarity'], reverse=True)
            selected_pathways = [p['pathway'] for p in pathway_scores[:max_pathways]]
        else:
            selected_pathways = pathways
        
        # For each selected pathway, choose similar metabolites
        results = []
        
        for pathway in selected_pathways:
            pathway_name = pathway.payload.get('pathway_name', 'Unknown')
            pathway_text = pathway.payload.get('text', '')
            
            # Get all metabolite IDs from this pathway
            pathway_metabolite_ids = set()
            for id_type in ['kegg_id', 'hmdb_id', 'pubchem_id']:
                ids = pathway.payload.get(id_type)
                if ids:
                    id_list = ids if isinstance(ids, list) else [ids]
                    pathway_metabolite_ids.update(id_list)
            
            # Remove excluded metabolites (includes input metabolite and already selected ones)
            candidate_ids = pathway_metabolite_ids - excluded_metabolite_ids

            if len(candidate_ids) == 0:
                continue
            
            # Group candidate IDs by type
            hmdb_ids = [mid for mid in candidate_ids if mid.startswith('HMDB')]
            kegg_ids_list = [mid for mid in candidate_ids if mid.startswith('C')]
            pubchem_ids_list = [mid for mid in candidate_ids 
                               if not mid.startswith('HMDB') and not mid.startswith('C')]
            
            # Build filter conditions
            filter_conditions = []
            if hmdb_ids:
                filter_conditions.append(FieldCondition(key="hmdb_id", match=MatchAny(any=hmdb_ids)))
            if kegg_ids_list:
                filter_conditions.append(FieldCondition(key="kegg_id", match=MatchAny(any=kegg_ids_list)))
            if pubchem_ids_list:
                filter_conditions.append(FieldCondition(key="pubchem_id", match=MatchAny(any=pubchem_ids_list)))
            
            if not filter_conditions:
                continue
            
            candidate_filter = Filter(should=filter_conditions)

            # Use precomputed query_bio and query_chem from above
            query_limit = max(metabolites_per_pathway, int(len(candidate_ids) * 0.5))

            # Batch bio and chem queries using query_batch_points
            if has_input_chem:
                responses = self.client.query_batch_points(
                    collection_name="biochemical_compounds",
                    requests=[
                        models.QueryRequest(
                            query=query_bio.tolist(),
                            using="bio",
                            filter=candidate_filter,
                            limit=query_limit,
                            with_payload=True
                        ),
                        models.QueryRequest(
                            query=query_chem.tolist(),
                            using="chem",
                            filter=candidate_filter,
                            limit=query_limit,
                            with_payload=True
                        ),
                    ],
                )
                bio_results = responses[0].points
                chem_results = responses[1].points
            else:
                # Only bio query when chem embedding is unavailable
                bio_results = self.client.query_points(
                    collection_name="biochemical_compounds",
                    query=query_bio.tolist(),
                    using="bio",
                    query_filter=candidate_filter,
                    limit=query_limit,
                    with_payload=True
                ).points
                chem_results = []
            
            if not bio_results and not chem_results:
                continue
            
            # Combine scores
            candidate_scores = _merge_bio_chem_scores(bio_results, chem_results)
            
            # Compute similarity for all candidates, deduplicating by names
            metabolite_candidates = []
            skipped_duplicates = 0
            # Initialize with input metabolite names to prevent duplicates
            input_text = input_metabolite.get('text', '')
            seen_names_in_pathway = _extract_names_from_text(input_text)

            for point_id, scores in candidate_scores.items():
                similarity = _compute_weighted_similarity(
                    scores['bio_score'], scores['chem_score'], bio_weight, chem_weight
                )

                if similarity >= duplicate_threshold:
                    skipped_duplicates += 1
                    continue

                met_text = scores['payload'].get('text', '').strip()
                met_names = _extract_names_from_text(met_text)

                # Skip if any name overlaps with already seen names
                if met_names & seen_names_in_pathway:
                    skipped_duplicates += 1
                    continue

                seen_names_in_pathway.update(met_names)
                metabolite_candidates.append({
                    'name': scores['payload'].get('name', 'Unknown'),
                    'text': met_text,
                    'payload': scores['payload'],
                    'similarity': similarity
                })

            # Sort by similarity and select top N
            metabolite_candidates.sort(key=lambda x: x['similarity'], reverse=True)
            selected_metabolites = metabolite_candidates[:metabolites_per_pathway]
            
            # Build pathway data with its metabolites grouped together
            pathway_data = {
                'pathway_name': pathway_name,
                'pathway_text': pathway_text,
                'metabolites': []
            }
            
            for metabolite in selected_metabolites:
                pathway_data['metabolites'].append({
                    'text': metabolite['text'],
                    'similarity': metabolite['similarity']
                })
                
                # Add to excluded set
                met_payload = metabolite['payload']
                for id_type in ['kegg_id', 'hmdb_id', 'pubchem_id']:
                    ids = met_payload.get(id_type)
                    if ids:
                        id_list = ids if isinstance(ids, list) else [ids]
                        excluded_metabolite_ids.update(id_list)
            
            # Only add pathway if we found metabolites
            if pathway_data['metabolites']:
                results.append(pathway_data)

        return results

