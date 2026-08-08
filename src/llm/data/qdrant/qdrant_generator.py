"""
Qdrant Database Generator for Biochemical Data

This script generates a Qdrant vector database with three collections:
1. biochemical_compounds - compounds from KEGG, HMDB, PubChem
2. pathways - biochemical pathways
3. reactions - reactions with enzyme information

Uses dual embeddings:
- ChemBERTa (chemical context)
- PubMedBERT (biological context)
"""

import os
from pathlib import Path
from typing import Dict
from dotenv import load_dotenv

# ==============================================================================
# CONFIGURATION - Load from .env before importing heavy libraries
# ==============================================================================

# Load .env from project root (metabolite-llm/.env)
SCRIPT_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Repo-relative fallbacks, used when .env does not set these
_SCRATCH = PROJECT_ROOT / ".cache"
_DATA_DIR = PROJECT_ROOT / "dataset"

# Paths from .env
HF_CACHE = Path(os.environ.get("HF_CACHE", str(_SCRATCH / "hf_cache")))
TORCH_CACHE = Path(os.environ.get("TORCH_CACHE", str(_SCRATCH / "torch_cache")))
TMP_DIR = Path(os.environ.get("TMP_DIR", str(_SCRATCH / "tmp")))
QDRANT_DIR = Path(os.environ.get("QDRANT_DIR", str(_SCRATCH / "qdrant_storage")))

# Data file paths from .env (with hardcoded fallbacks)
COMPOUNDS_FILE = Path(os.environ.get("COMPOUNDS_FILE", str(_DATA_DIR / "combined_compounds.parquet")))
PATHWAYS_FILE = Path(os.environ.get("PATHWAYS_FILE", str(_DATA_DIR / "combined_pathways.parquet")))
REACTIONS_FILE = Path(os.environ.get("REACTIONS_FILE", str(_DATA_DIR / "combined_reactions.parquet")))
ENZYMES_FILE = Path(os.environ.get("ENZYMES_FILE", str(_DATA_DIR / "combined_enzymes.parquet")))

# Create directories
for d in (HF_CACHE, TORCH_CACHE, TMP_DIR, QDRANT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Set environment variables BEFORE importing transformers/torch
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE)
os.environ["HF_DATASETS_CACHE"] = os.environ.get("HF_DATASETS_CACHE", str(HF_CACHE / "datasets"))
os.environ["TORCH_HOME"] = str(TORCH_CACHE)
os.environ["TMPDIR"] = str(TMP_DIR)
os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)

# ==============================================================================
# IMPORTS (after environment is configured)
# ==============================================================================

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, PayloadSchemaType
import torch
from transformers import AutoTokenizer, AutoModel

# Import cleaning functions from shared_utils
from llm.data.shared_utils import (
    clean_references,
    strip_html_tags,
    clean_placeholders,
    fix_truncated_words,
    fix_spacing,
    flatten_ids,
    get_text_content,
)
from tqdm import tqdm
import hashlib
import random

# ==============================================================================
# MODEL CONFIGURATION
# ==============================================================================

CHEM_MODEL_NAME = "seyonec/ChemBERTa-zinc-base-v1"
BIO_MODEL_NAME = "NeuML/pubmedbert-base-embeddings"
EMBEDDING_BATCH_SIZE = 128       # GPU forward pass batch size (H100-80GB)
CHUNK_SIZE = 2000                # Rows per processing chunk (RAM control)
QDRANT_UPSERT_BATCH_SIZE = 100   # Qdrant upsert batch size
MAX_LENGTH = 512
MAX_PATHWAYS_PER_COMPOUND = 8


# ==============================================================================
# PATHWAY MAPPING FUNCTIONS
# ==============================================================================

def build_compound_to_pathways(df_pathways: pd.DataFrame) -> dict:
    """Build mapping from compound IDs (kegg_id, hmdb_id) to pathway names."""
    compound_id_to_pathways = {}

    for _, row in df_pathways.iterrows():
        pathway_name = get_text_content(row.get('name', ''))
        if not pathway_name:
            continue

        # Map all kegg_ids to this pathway
        for kid in flatten_ids(row.get('kegg_id')):
            if kid not in compound_id_to_pathways:
                compound_id_to_pathways[kid] = set()
            compound_id_to_pathways[kid].add(pathway_name)

        # Map all hmdb_ids to this pathway
        for hid in flatten_ids(row.get('hmdb_id')):
            if hid not in compound_id_to_pathways:
                compound_id_to_pathways[hid] = set()
            compound_id_to_pathways[hid].add(pathway_name)

    return compound_id_to_pathways


def get_pathways_for_compound(row, compound_to_pathways: dict) -> list:
    """Get pathway names for a compound row."""
    pathway_names = set()

    for kid in flatten_ids(row.get('kegg_id')):
        if kid in compound_to_pathways:
            pathway_names.update(compound_to_pathways[kid])

    for hid in flatten_ids(row.get('hmdb_id')):
        if hid in compound_to_pathways:
            pathway_names.update(compound_to_pathways[hid])

    return list(pathway_names)


def deterministic_id(s: str) -> int:
    """Generate deterministic 63-bit ID from string using SHA256."""
    return int(hashlib.sha256(s.encode()).hexdigest()[:15], 16)

# ==============================================================================
# UTILITY FUNCTIONS
# ==============================================================================

def clean_text(text: str) -> str:
    """Clean text with comprehensive cleaning pipeline."""
    if not text:
        return text

    # 1. Clean references (PMID, EC, bracket citations)
    text = clean_references(text)

    # 2. Strip HTML tags and entities
    text = strip_html_tags(text)

    # 3. Clean placeholders ("not found", "has data available")
    text = clean_placeholders(text)

    # 4. Fix truncated words
    text = fix_truncated_words(text)

    # 5. Fix spacing issues
    text = fix_spacing(text)

    return text


def get_embedding(
    text: str,
    tokenizer,
    model,
    device: str,
    max_length: int = MAX_LENGTH
) -> np.ndarray:
    """Generate embedding for a single text using specified model."""
    if not text or not text.strip():
        return np.zeros(model.config.hidden_size)

    with torch.no_grad():
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True,
        ).to(device)

        outputs = model(**inputs)
        embedding = outputs.last_hidden_state.mean(dim=1).cpu().numpy()[0]

    # L2-normalize
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm

    return embedding


def get_embeddings_batch(
    texts: list,
    tokenizer,
    model,
    device: str,
    max_length: int = MAX_LENGTH,
    batch_size: int = EMBEDDING_BATCH_SIZE,
    desc: str = "Embedding",
) -> np.ndarray:
    """Generate L2-normalized embeddings for a list of texts in batches.

    Mirrors the pattern in models.py but as an independent function
    (no RAGConfig/EmbeddingModels dependency). Uses attention-mask-weighted
    mean pooling so padded tokens don't affect the result.
    """
    if not texts:
        return np.array([])

    hidden_size = model.config.hidden_size

    # Separate valid (non-empty) texts from blanks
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
        for i in tqdm(range(0, len(valid_texts), batch_size),
                      total=num_batches, desc=desc, leave=False):
            batch_texts = valid_texts[i:i + batch_size]

            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding="longest",
            ).to(device)

            outputs = model(**inputs)

            # Attention-mask-weighted mean pooling
            attention_mask = inputs["attention_mask"]
            hidden_states = outputs.last_hidden_state
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            embeddings = sum_embeddings / sum_mask

            all_embeddings.append(embeddings.cpu().numpy())

    valid_embeddings = np.vstack(all_embeddings)

    # Vectorized L2 normalization
    norms = np.linalg.norm(valid_embeddings, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1)
    valid_embeddings = valid_embeddings / norms

    # Reconstruct full array (zeros for empty texts)
    result = np.zeros((len(texts), hidden_size))
    for idx, emb in zip(valid_indices, valid_embeddings):
        result[idx] = emb

    return result


# ==============================================================================
# DOCUMENT PREPARATION FUNCTIONS
# ==============================================================================

def prepare_compound_document(row: pd.Series, compound_to_pathways: dict = None) -> tuple:
    """Prepare compound document text and metadata."""
    description_parts = []

    # Names
    if pd.notna(row["kegg_name"]):
        description_parts.append(f"KEGG Name: {row['kegg_name']}")
    if pd.notna(row["hmdb_name"]):
        description_parts.append(f"HMDB Name: {row['hmdb_name']}")
    if pd.notna(row["pubchem_name"]):
        description_parts.append(f"PubChem Name: {row['pubchem_name']}")

    # Classification levels
    meta_level_1 = row.get("meta_level_1")
    meta_level_2 = row.get("meta_level_2")
    if pd.notna(meta_level_1) and pd.notna(meta_level_2):
        description_parts.append(f"Classification: {meta_level_1} > {meta_level_2}")
    elif pd.notna(meta_level_1):
        description_parts.append(f"Classification: {meta_level_1}")
    elif pd.notna(meta_level_2):
        description_parts.append(f"Classification: {meta_level_2}")

    # Pathways (after classification, before descriptions)
    if compound_to_pathways:
        pathway_names = get_pathways_for_compound(row, compound_to_pathways)
        if pathway_names:
            selected = random.sample(
                pathway_names,
                min(len(pathway_names), MAX_PATHWAYS_PER_COMPOUND)
            )
            description_parts.append(f"Pathways: {', '.join(selected)}")

    # HMDB description
    hmdb_desc = row["hmdb_description"]
    if hmdb_desc is not None and not (isinstance(hmdb_desc, float) and pd.isna(hmdb_desc)):
        if isinstance(hmdb_desc, (list, np.ndarray)):
            hmdb_desc_text = " ".join(
                clean_text(str(d)) for d in hmdb_desc if pd.notna(d)
            )
            if hmdb_desc_text.strip():
                description_parts.append(f"HMDB Description: {hmdb_desc_text}")
        else:
            cleaned_hmdb = clean_text(str(hmdb_desc))
            if cleaned_hmdb.strip():
                description_parts.append(f"HMDB Description: {cleaned_hmdb}")

    # PubChem description
    pubchem_desc = row["pubchem_description"]
    if pubchem_desc is not None and not (isinstance(pubchem_desc, float) and pd.isna(pubchem_desc)):
        if isinstance(pubchem_desc, (list, np.ndarray)):
            pubchem_desc_text = " ".join(
                clean_text(str(d)) for d in pubchem_desc if pd.notna(d)
            )
            if pubchem_desc_text.strip():
                description_parts.append(f"PubChem Description: {pubchem_desc_text}")
        else:
            cleaned_pubchem = clean_text(str(pubchem_desc))
            if cleaned_pubchem.strip():
                description_parts.append(f"PubChem Description: {cleaned_pubchem}")

    document_text = "\n".join(description_parts)

    # Metadata
    metadata: Dict[str, object] = {}
    metadata_fields = [
        "kegg_id", "pubchem_id", "hmdb_id",
        "kegg_pathway_id", "smpdb_id", "kegg_reaction_id",
    ]

    for field in metadata_fields:
        value = row[field]
        if value is None:
            continue
        if isinstance(value, (list, np.ndarray)):
            clean_values = [str(v) for v in value if pd.notna(v) and v != "None"]
            if clean_values:
                metadata[field] = clean_values if len(clean_values) > 1 else clean_values[0]
        elif pd.notna(value) and value != "None":
            metadata[field] = str(value)

    # Preferred name
    if pd.notna(row["hmdb_name"]):
        metadata["compound_name"] = row["hmdb_name"]
    elif pd.notna(row["kegg_name"]):
        metadata["compound_name"] = row["kegg_name"]
    elif pd.notna(row["pubchem_name"]):
        metadata["compound_name"] = row["pubchem_name"]

    # Formula and SMILES
    if pd.notna(row["formula"]):
        metadata["formula"] = row["formula"]
    if pd.notna(row["smiles"]):
        metadata["smiles"] = row["smiles"]

    return document_text, metadata


def prepare_pathway_document(row: pd.Series) -> tuple:
    """Prepare pathway document text and metadata."""
    description_parts = []

    if pd.notna(row['name']):
        description_parts.append(f"Pathway: {row['name']}")

    # Get both description sources (SMPDB first when both available)
    smpdb_desc = row.get('smpdb_description')
    kegg_desc = row.get('kegg_description')

    if pd.notna(smpdb_desc) and pd.notna(kegg_desc):
        description_parts.append(f"SMPDB Description: {smpdb_desc}")
        description_parts.append(f"KEGG Description: {kegg_desc}")
    elif pd.notna(smpdb_desc):
        description_parts.append(f"Description: {smpdb_desc}")
    elif pd.notna(kegg_desc):
        description_parts.append(f"Description: {kegg_desc}")

    document_text = "\n".join(description_parts)

    metadata = {}
    if pd.notna(row['smpdb_id']):
        metadata['smpdb_id'] = str(row['smpdb_id'])
    if pd.notna(row['kegg_map_id']) and row['kegg_map_id'] != 'NaN':
        metadata['kegg_map_id'] = str(row['kegg_map_id'])
    if pd.notna(row['name']):
        metadata['pathway_name'] = str(row['name'])

    # Metabolite IDs
    for id_field in ['kegg_id', 'pubchem_id', 'hmdb_id']:
        ids = row[id_field]
        if ids is not None:
            if isinstance(ids, (list, np.ndarray)):
                clean_ids = [str(v) for v in ids if pd.notna(v) and v != "None"]
                if clean_ids:
                    metadata[id_field] = clean_ids if len(clean_ids) > 1 else clean_ids[0]
            elif pd.notna(ids) and ids != "None":
                metadata[id_field] = str(ids)

    return document_text, metadata


def prepare_reaction_document(row: pd.Series, enzyme_df: pd.DataFrame) -> tuple:
    """Prepare reaction document text and metadata."""
    description_parts = []

    if pd.notna(row.get('NAME')) and row.get('NAME') != 'None':
        description_parts.append(f"Reaction name: {row['NAME']}")
    if pd.notna(row.get('DEFINITION')) and row.get('DEFINITION') != 'None':
        description_parts.append(f"Definition: {row['DEFINITION']}")

    # Classification levels
    level_1 = row.get('level_1')
    level_2 = row.get('level_2')
    if pd.notna(level_1) and pd.notna(level_2):
        description_parts.append(f"Classification: {level_1} > {level_2}")
    elif pd.notna(level_1):
        description_parts.append(f"Classification: {level_1}")
    elif pd.notna(level_2):
        description_parts.append(f"Classification: {level_2}")

    # Add enzyme information
    enzyme_col = row['ENZYME']
    enzyme_ids = []

    if enzyme_col is not None and not (isinstance(enzyme_col, str) and enzyme_col == 'None'):
        if isinstance(enzyme_col, (list, np.ndarray)):
            enzyme_ids = [str(e).strip() for e in enzyme_col if pd.notna(e) and str(e) != 'None']
        elif pd.notna(enzyme_col):
            enzyme_ids = [str(enzyme_col).strip()]

    for enzyme_id in enzyme_ids:
        if enzyme_id in enzyme_df.index:
            enzyme_row = enzyme_df.loc[enzyme_id]
            enzyme_name = enzyme_row.get('NAME') if pd.notna(enzyme_row.get('NAME')) else None
            enzyme_comment = enzyme_row.get('COMMENT') if pd.notna(enzyme_row.get('COMMENT')) else None

            if enzyme_name or enzyme_comment:
                enzyme_info = ""
                if enzyme_name:
                    enzyme_info += f"Enzyme involved in the reaction: {enzyme_name}\n"
                if enzyme_comment:
                    enzyme_info += f"Enzyme comment: {enzyme_comment}"
                description_parts.append(enzyme_info)

    document_text = "\n".join(description_parts)

    metadata = {}
    if row.name is not None:
        metadata['reaction_id'] = str(row.name)

    # Metabolite IDs
    for id_field in ['kegg_id', 'pubchem_id', 'hmdb_id']:
        ids = row[id_field]
        if ids is not None:
            if isinstance(ids, (list, np.ndarray)):
                clean_ids = [str(v) for v in ids if pd.notna(v) and v != "None"]
                if clean_ids:
                    metadata[id_field] = clean_ids if len(clean_ids) > 1 else clean_ids[0]
            elif pd.notna(ids) and ids != "None":
                metadata[id_field] = str(ids)

    return document_text, metadata


# ==============================================================================
# COLLECTION CREATION FUNCTIONS
# ==============================================================================

def create_compounds_collection(
    client: QdrantClient,
    df: pd.DataFrame,
    compound_to_pathways: dict,
    chem_tokenizer, chem_model,
    bio_tokenizer, bio_model,
    device: str
):
    """Create and populate the biochemical_compounds collection."""
    collection_name = "biochemical_compounds"

    # Determine dimensions
    chem_dim = chem_model.config.hidden_size
    bio_dim = bio_model.config.hidden_size

    # Delete existing collection
    try:
        client.delete_collection(collection_name=collection_name)
        print(f"Deleted existing collection '{collection_name}'")
    except Exception:
        print(f"No existing collection '{collection_name}' to delete")

    # Create collection
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "chem": VectorParams(size=chem_dim, distance=Distance.COSINE),
            "bio": VectorParams(size=bio_dim, distance=Distance.COSINE),
        },
    )
    print(f"Created collection '{collection_name}' with dual embeddings")

    # Process in chunks
    total = len(df)
    total_uploaded = 0
    num_chunks = (total + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"\nProcessing {total} compounds in {num_chunks} chunks of {CHUNK_SIZE}...")

    for chunk_start in tqdm(range(0, total, CHUNK_SIZE), total=num_chunks, desc="Compounds"):
        chunk_end = min(chunk_start + CHUNK_SIZE, total)
        chunk_df = df.iloc[chunk_start:chunk_end]
        chunk_num = chunk_start // CHUNK_SIZE + 1
        print(f"\n--- Chunk {chunk_num}/{num_chunks} (rows {chunk_start}-{chunk_end - 1}) ---")

        # Phase 1: Prepare texts and metadata
        bio_texts = []
        chem_texts = []
        chem_mask = []  # True if this row has SMILES
        row_indices = []
        metadatas = []

        for idx, row in chunk_df.iterrows():
            document_text, metadata = prepare_compound_document(row, compound_to_pathways)
            if not document_text.strip():
                continue
            bio_texts.append(document_text)
            metadatas.append({"text": document_text, **metadata})
            row_indices.append(int(idx))

            smiles = row["smiles"]
            has_smiles = pd.notna(smiles) and str(smiles).strip() != ""
            chem_mask.append(has_smiles)
            chem_texts.append(str(smiles) if has_smiles else "")

        if not bio_texts:
            continue

        # Phase 2: Batch embeddings
        bio_embeddings = get_embeddings_batch(
            bio_texts, bio_tokenizer, bio_model, device,
            desc=f"Bio embed chunk {chunk_num}"
        )

        # Only embed SMILES that exist
        smiles_to_embed = [t for t, m in zip(chem_texts, chem_mask) if m]
        chem_embeddings = None
        if smiles_to_embed:
            chem_embeddings = get_embeddings_batch(
                smiles_to_embed, chem_tokenizer, chem_model, device,
                desc=f"Chem embed chunk {chunk_num}"
            )

        # Phase 3: Build PointStructs
        points = []
        chem_counter = 0
        for i in range(len(bio_texts)):
            vectors = {"bio": bio_embeddings[i].tolist()}
            if chem_mask[i] and chem_embeddings is not None:
                vectors["chem"] = chem_embeddings[chem_counter].tolist()
                chem_counter += 1

            points.append(PointStruct(
                id=row_indices[i],
                vector=vectors,
                payload=metadatas[i],
            ))

        # Phase 4: Upload and free memory
        upload_batches(client, collection_name, points)
        total_uploaded += len(points)
        del bio_texts, chem_texts, chem_mask, bio_embeddings, chem_embeddings, points, metadatas

    print(f"\nTotal compounds uploaded: {total_uploaded}")
    return total_uploaded


def create_pathways_collection(
    client: QdrantClient,
    df: pd.DataFrame,
    bio_tokenizer, bio_model,
    device: str
):
    """Create and populate the pathways collection (bio embeddings only)."""
    collection_name = "pathways"

    bio_dim = bio_model.config.hidden_size

    try:
        client.delete_collection(collection_name=collection_name)
        print(f"Deleted existing collection '{collection_name}'")
    except Exception:
        print(f"No existing collection '{collection_name}' to delete")

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "bio": VectorParams(size=bio_dim, distance=Distance.COSINE),
        },
    )
    print(f"Created collection '{collection_name}' with bio embeddings")

    total = len(df)
    total_uploaded = 0
    num_chunks = (total + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"\nProcessing {total} pathways in {num_chunks} chunks of {CHUNK_SIZE}...")

    for chunk_start in tqdm(range(0, total, CHUNK_SIZE), total=num_chunks, desc="Pathways"):
        chunk_end = min(chunk_start + CHUNK_SIZE, total)
        chunk_df = df.iloc[chunk_start:chunk_end]
        chunk_num = chunk_start // CHUNK_SIZE + 1
        print(f"\n--- Chunk {chunk_num}/{num_chunks} (rows {chunk_start}-{chunk_end - 1}) ---")

        # Phase 1: Prepare texts and metadata
        bio_texts = []
        row_indices = []
        metadatas = []

        for idx, row in chunk_df.iterrows():
            document_text, metadata = prepare_pathway_document(row)
            if not document_text.strip():
                continue
            bio_texts.append(document_text)
            metadatas.append({"text": document_text, **metadata})
            row_indices.append(int(idx))

        if not bio_texts:
            continue

        # Phase 2: Batch embeddings
        bio_embeddings = get_embeddings_batch(
            bio_texts, bio_tokenizer, bio_model, device,
            desc=f"Bio embed chunk {chunk_num}"
        )

        # Phase 3: Build PointStructs
        points = [
            PointStruct(
                id=row_indices[i],
                vector={"bio": bio_embeddings[i].tolist()},
                payload=metadatas[i],
            )
            for i in range(len(bio_texts))
        ]

        # Phase 4: Upload and free memory
        upload_batches(client, collection_name, points)
        total_uploaded += len(points)
        del bio_texts, bio_embeddings, points, metadatas

    print(f"\nTotal pathways uploaded: {total_uploaded}")
    return total_uploaded


def create_reactions_collection(
    client: QdrantClient,
    reaction_df: pd.DataFrame,
    enzyme_df: pd.DataFrame,
    bio_tokenizer, bio_model,
    device: str
):
    """Create and populate the reactions collection (bio embeddings only)."""
    collection_name = "reactions"

    bio_dim = bio_model.config.hidden_size

    try:
        client.delete_collection(collection_name=collection_name)
        print(f"Deleted existing collection '{collection_name}'")
    except Exception:
        print(f"No existing collection '{collection_name}' to delete")

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "bio": VectorParams(size=bio_dim, distance=Distance.COSINE),
        },
    )
    print(f"Created collection '{collection_name}' with bio embeddings")

    total = len(reaction_df)
    total_uploaded = 0
    num_chunks = (total + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"\nProcessing {total} reactions in {num_chunks} chunks of {CHUNK_SIZE}...")

    for chunk_start in tqdm(range(0, total, CHUNK_SIZE), total=num_chunks, desc="Reactions"):
        chunk_end = min(chunk_start + CHUNK_SIZE, total)
        chunk_df = reaction_df.iloc[chunk_start:chunk_end]
        chunk_num = chunk_start // CHUNK_SIZE + 1
        print(f"\n--- Chunk {chunk_num}/{num_chunks} (rows {chunk_start}-{chunk_end - 1}) ---")

        # Phase 1: Prepare texts and metadata
        bio_texts = []
        point_ids = []
        metadatas = []

        for idx, row in chunk_df.iterrows():
            document_text, metadata = prepare_reaction_document(row, enzyme_df)
            if not document_text.strip():
                continue
            bio_texts.append(document_text)
            metadatas.append({"text": document_text, **metadata})
            point_ids.append(deterministic_id(str(idx)))

        if not bio_texts:
            continue

        # Phase 2: Batch embeddings
        bio_embeddings = get_embeddings_batch(
            bio_texts, bio_tokenizer, bio_model, device,
            desc=f"Bio embed chunk {chunk_num}"
        )

        # Phase 3: Build PointStructs
        points = [
            PointStruct(
                id=point_ids[i],
                vector={"bio": bio_embeddings[i].tolist()},
                payload=metadatas[i],
            )
            for i in range(len(bio_texts))
        ]

        # Phase 4: Upload and free memory
        upload_batches(client, collection_name, points)
        total_uploaded += len(points)
        del bio_texts, bio_embeddings, points, metadatas

    print(f"\nTotal reactions uploaded: {total_uploaded}")
    return total_uploaded


def upload_batches(client: QdrantClient, collection_name: str, points: list):
    """Upload points to Qdrant in batches."""
    if not points:
        print(f"\nNo points to upload to '{collection_name}'")
        return

    print(f"\nUploading {len(points)} points to '{collection_name}'...")
    for i in range(0, len(points), QDRANT_UPSERT_BATCH_SIZE):
        batch = points[i:i + QDRANT_UPSERT_BATCH_SIZE]
        client.upsert(collection_name=collection_name, points=batch)
        print(f"Uploaded batch {i // QDRANT_UPSERT_BATCH_SIZE + 1}/{(len(points) - 1) // QDRANT_UPSERT_BATCH_SIZE + 1}")

    print(f"Successfully uploaded {len(points)} points to '{collection_name}'")


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

def main():
    print("=" * 80)
    print("Qdrant Database Generator for Biochemical Data")
    print("=" * 80)

    # Device setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")
    if device == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    # Load models
    print("\nLoading ChemBERTa model...")
    chem_tokenizer = AutoTokenizer.from_pretrained(CHEM_MODEL_NAME)
    chem_model = AutoModel.from_pretrained(CHEM_MODEL_NAME).to(device)
    chem_model.eval()

    print("Loading PubMedBERT model...")
    bio_tokenizer = AutoTokenizer.from_pretrained(BIO_MODEL_NAME)
    bio_model = AutoModel.from_pretrained(BIO_MODEL_NAME).to(device)
    bio_model.eval()

    print("Models loaded successfully!")
    print(f"Embedding dimension: {chem_model.config.hidden_size}")

    # Initialize Qdrant client
    print(f"\nInitializing Qdrant client at: {QDRANT_DIR}")
    client = QdrantClient(path=str(QDRANT_DIR))

    # Load pathways first to build compound-pathway mapping
    print("\nLoading pathways for compound-pathway mapping...")
    print(f"Loading: {PATHWAYS_FILE}")
    pathways_df = pd.read_parquet(PATHWAYS_FILE)
    print(f"Loaded {len(pathways_df)} pathways")

    # Build compound to pathways mapping
    print("Building compound-to-pathways mapping...")
    compound_to_pathways = build_compound_to_pathways(pathways_df)
    print(f"Mapped {len(compound_to_pathways)} compound IDs to pathways")

    # 1. Compounds
    print("\n" + "=" * 80)
    print("COLLECTION 1: Biochemical Compounds")
    print("=" * 80)
    print(f"Loading: {COMPOUNDS_FILE}")
    compounds_df = pd.read_parquet(COMPOUNDS_FILE)
    print(f"Loaded {len(compounds_df)} compounds")

    compounds_count = create_compounds_collection(
        client, compounds_df,
        compound_to_pathways,
        chem_tokenizer, chem_model,
        bio_tokenizer, bio_model,
        device
    )

    # 2. Pathways
    print("\n" + "=" * 80)
    print("COLLECTION 2: Pathways")
    print("=" * 80)

    pathways_count = create_pathways_collection(
        client, pathways_df,
        bio_tokenizer, bio_model,
        device
    )

    # 3. Reactions
    print("\n" + "=" * 80)
    print("COLLECTION 3: Reactions")
    print("=" * 80)
    print(f"Loading: {REACTIONS_FILE}")
    print(f"Loading: {ENZYMES_FILE}")
    reaction_df = pd.read_parquet(REACTIONS_FILE)
    enzyme_df = pd.read_parquet(ENZYMES_FILE)
    print(f"Loaded {len(reaction_df)} reactions and {len(enzyme_df)} enzymes")

    reactions_count = create_reactions_collection(
        client, reaction_df, enzyme_df,
        bio_tokenizer, bio_model,
        device
    )

    # 4. Payload indexes
    print("\n" + "=" * 80)
    print("CREATING PAYLOAD INDEXES")
    print("=" * 80)
    index_collections = ["biochemical_compounds", "reactions", "pathways"]
    index_fields = ["kegg_id", "hmdb_id", "pubchem_id"]
    for coll in index_collections:
        for field in index_fields:
            try:
                client.create_payload_index(
                    collection_name=coll,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
                print(f"  Created index on '{coll}.{field}'")
            except Exception as e:
                if "already exists" in str(e).lower():
                    print(f"  Index on '{coll}.{field}' already exists")
                else:
                    print(f"  Failed to create index on '{coll}.{field}': {e}")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"biochemical_compounds: {compounds_count} points")
    print(f"pathways: {pathways_count} points")
    print(f"reactions: {reactions_count} points")
    print(f"\nQdrant database saved to: {QDRANT_DIR}")
    print("Done!")


if __name__ == "__main__":
    main()
