"""
Configuration module for RAG Pipeline.

This module handles all configuration settings including:
- Environment variables for caching
- Model names and paths
- Pipeline parameters
- Device configuration

Environment variables (can be set in .env file):
- SCRATCH_PATH: Base path for scratch storage
- HF_CACHE: HuggingFace cache directory
- TORCH_CACHE: PyTorch cache directory
- TMP_DIR: Temporary directory
- QDRANT_DIR: Qdrant storage directory
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# Load .env file if it exists (before any path configuration)
from dotenv import load_dotenv
load_dotenv()

# ==== CONFIGURE SCRATCH PATHS FIRST (before any heavy imports) ====
# This MUST happen at module load time, before torch/transformers are imported
# Priority: .env file > repo-relative defaults
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SCRATCH = _REPO_ROOT / ".cache"
_DEFAULT_CHECKPOINT_BASE = _REPO_ROOT / "checkpoints"
_SCRATCH = Path(os.getenv("SCRATCH_PATH", str(_DEFAULT_SCRATCH)))
# Shared with llm/utils.py so CPT/SFT and RAG hit the same model cache
_HF_CACHE = Path(os.getenv("HF_CACHE", str(_SCRATCH / ".cache/huggingface")))
_TORCH_CACHE = Path(os.getenv("TORCH_CACHE", str(_SCRATCH / "torch_cache")))
_TMP_DIR = Path(os.getenv("TMP_DIR", str(_SCRATCH / "tmp")))
_QDRANT_DIR = Path(os.getenv("QDRANT_DIR", str(_SCRATCH / "qdrant_metabolite")))
_CHECKPOINT_BASE = Path(os.getenv("CHECKPOINT_BASE_DIR", str(_DEFAULT_CHECKPOINT_BASE)))

# Create directories
for _d in (_HF_CACHE, _TORCH_CACHE, _TMP_DIR, _QDRANT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Set environment variables BEFORE importing torch
os.environ["HF_HOME"] = str(_HF_CACHE)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(_HF_CACHE)
os.environ["TORCH_HOME"] = str(_TORCH_CACHE)
os.environ["TMPDIR"] = str(_TMP_DIR)
os.environ["TEMP"] = str(_TMP_DIR)
os.environ["TMP"] = str(_TMP_DIR)

print(f"✓ Environment configured: cache at {_SCRATCH}")

# Now import torch (after environment is set up)
import torch


@dataclass
class RAGConfig:
    """
    Configuration class for the RAG pipeline.
    
    This class stores all configurable parameters and handles
    environment setup for model caching.
    
    Attributes:
        scratch_path: Base path for scratch storage
        hf_cache: HuggingFace cache directory
        torch_cache: PyTorch cache directory
        tmp_dir: Temporary directory
        qdrant_dir: Qdrant storage directory
        checkpoint_base_dir: Base directory for model checkpoints
        
        chem_model_name: ChemBERTa model name
        bio_model_name: PubMedBERT model name
        llm_model_name: Qwen LLM model name
        adapter_path: Optional LoRA adapter -- Hub repo id, absolute path, or a
            path relative to checkpoint_base_dir (see resolve_adapter)
        
        max_reaction_metabolites: Max metabolites from reactions (Step 2)
        max_pathways: Max pathways to select (Step 3)
        metabolites_per_pathway: Metabolites per pathway (Step 3)
        duplicate_similarity_threshold: Skip metabolites above this similarity
        
        bio_weight: Weight for biological similarity
        chem_weight: Weight for chemical similarity
        
        device: Compute device ('cuda' or 'cpu')
    """
    
    # Storage paths (defaults to the module-level paths)
    scratch_path: Path = field(default_factory=lambda: _SCRATCH)
    hf_cache: Path = field(default_factory=lambda: _HF_CACHE)
    torch_cache: Path = field(default_factory=lambda: _TORCH_CACHE)
    tmp_dir: Path = field(default_factory=lambda: _TMP_DIR)
    qdrant_dir: Path = field(default_factory=lambda: _QDRANT_DIR)
    checkpoint_base_dir: Path = field(default_factory=lambda: _CHECKPOINT_BASE)
    
    # Model names
    chem_model_name: str = "seyonec/ChemBERTa-zinc-base-v1"
    bio_model_name: str = "NeuML/pubmedbert-base-embeddings"
    llm_model_name: str = "Qwen/Qwen3-4B-Instruct-2507"
    adapter_path: Optional[str] = None
    
    # Pipeline parameters
    max_reaction_metabolites: int = 3
    max_pathways: int = 3
    metabolites_per_pathway: int = 1
    max_reactions_per_metabolite: int = 5
    duplicate_similarity_threshold: float = 0.98
    
    # Similarity weights
    bio_weight: float = 0.5
    chem_weight: float = 0.5

    # Query and performance limits (for memory optimization)
    embedding_batch_size: int = 32  # Batch size for batch embedding
    embedding_cache_size: int = 1024  # Number of embeddings to cache

    # Device configuration
    device: Optional[str] = None
    
    def __post_init__(self):
        """Initialize derived paths and setup environment."""
        # Determine device
        if self.device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # If custom paths are provided, update environment
        if self.scratch_path != _SCRATCH:
            self._setup_custom_environment()
    
    def _setup_custom_environment(self):
        """Set up custom environment if non-default paths are used."""
        # Create directories
        for d in (self.hf_cache, self.torch_cache, self.tmp_dir, self.qdrant_dir, self.checkpoint_base_dir):
            d.mkdir(parents=True, exist_ok=True)
        
        # Set environment variables
        os.environ["HF_HOME"] = str(self.hf_cache)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(self.hf_cache)
        os.environ["TORCH_HOME"] = str(self.torch_cache)
        os.environ["TMPDIR"] = str(self.tmp_dir)
        os.environ["TEMP"] = str(self.tmp_dir)
        os.environ["TMP"] = str(self.tmp_dir)
        
        print(f"✓ Environment updated: cache at {self.scratch_path}")

    def resolve_adapter(self) -> Optional[str]:
        """Resolve adapter_path to whatever `PeftModel.from_pretrained` should get.

        Three accepted forms, checked in order:
          - an absolute path                     -> used as is
          - a path under checkpoint_base_dir     -> joined (e.g. "instruct/qwen3-...")
          - anything else                        -> a Hub repo id (e.g. "MetaboLLM/MetaboLLM-Qwen3-4B")

        The Hub case is why this cannot just be `checkpoint_base_dir / adapter_path`:
        a repo id is a *relative* path, so joining would silently turn it into
        "<checkpoint_base_dir>/MetaboLLM/MetaboLLM-Qwen3-4B" and fail to load.
        """
        if self.adapter_path is None:
            return None
        path = Path(self.adapter_path)
        if path.is_absolute():
            return str(path)
        local = self.checkpoint_base_dir / path
        if local.exists():
            return str(local)
        return self.adapter_path

    def print_config(self):
        """Print configuration summary."""
        print("\n" + "="*60)
        print("RAG PIPELINE CONFIGURATION")
        print("="*60)
        print(f"Device: {self.device}")
        if self.device == "cuda":
            print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
        print(f"\nCache Location: {self.scratch_path}")
        print(f"Checkpoint Base: {self.checkpoint_base_dir}")
        print(f"\nModels:")
        print(f"  Chemical: {self.chem_model_name}")
        print(f"  Biological: {self.bio_model_name}")
        print(f"  LLM: {self.llm_model_name}")
        if self.adapter_path:
            print(f"  Adapter: {self.adapter_path}")
            print(f"  Adapter Resolved: {self.resolve_adapter()}")
        print(f"\nPipeline Parameters:")
        print(f"  Max Reaction Metabolites: {self.max_reaction_metabolites}")
        print(f"  Max Pathways: {self.max_pathways}")
        print(f"  Metabolites per Pathway: {self.metabolites_per_pathway}")
        print(f"  Duplicate Threshold: {self.duplicate_similarity_threshold}")
        print(f"\nSimilarity Weights:")
        print(f"  Bio Weight: {self.bio_weight}")
        print(f"  Chem Weight: {self.chem_weight}")
        print(f"\nPerformance Settings:")
        print(f"  Embedding Batch Size: {self.embedding_batch_size}")
        print(f"  Embedding Cache Size: {self.embedding_cache_size}")
        print("="*60 + "\n")
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return {
            'scratch_path': str(self.scratch_path),
            'hf_cache': str(self.hf_cache),
            'torch_cache': str(self.torch_cache),
            'tmp_dir': str(self.tmp_dir),
            'qdrant_dir': str(self.qdrant_dir),
            'checkpoint_base_dir': str(self.checkpoint_base_dir),
            'chem_model_name': self.chem_model_name,
            'bio_model_name': self.bio_model_name,
            'llm_model_name': self.llm_model_name,
            'adapter_path': self.adapter_path,
            'max_reaction_metabolites': self.max_reaction_metabolites,
            'max_pathways': self.max_pathways,
            'metabolites_per_pathway': self.metabolites_per_pathway,
            'duplicate_similarity_threshold': self.duplicate_similarity_threshold,
            'bio_weight': self.bio_weight,
            'chem_weight': self.chem_weight,
            'embedding_batch_size': self.embedding_batch_size,
            'embedding_cache_size': self.embedding_cache_size,
            'device': self.device,
        }
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> 'RAGConfig':
        """Create configuration from dictionary."""
        # Convert string paths back to Path objects
        path_keys = ['scratch_path', 'hf_cache', 'torch_cache', 'tmp_dir', 'qdrant_dir', 'checkpoint_base_dir']
        for key in path_keys:
            if key in config_dict and config_dict[key] is not None:
                config_dict[key] = Path(config_dict[key])
        return cls(**config_dict)
