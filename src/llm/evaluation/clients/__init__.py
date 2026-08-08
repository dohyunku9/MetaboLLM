"""Client factory for model backends."""

from typing import Optional, Tuple

from .base import BaseModelClient, GenerationResult

__all__ = [
    "BaseModelClient",
    "GenerationResult",
    "parse_model_id",
    "create_client",
]


def parse_model_id(model_id: str) -> Tuple[str, str]:
    """
    Parse model ID to determine backend and model name.

    Args:
        model_id: Model identifier with optional prefix
            - "api/gpt-5-mini-2025-08-07" -> ("api", "gpt-5-mini-2025-08-07")
            - "Qwen/Qwen3-4B-Instruct" -> ("huggingface", "Qwen/Qwen3-4B-Instruct")
            - "openai/gpt-oss-120b" -> ("huggingface", "openai/gpt-oss-120b")

    Returns:
        Tuple of (backend, model_name)
    """
    if model_id.startswith("api/"):
        return "api", model_id[4:]  # Remove "api/" prefix
    else:
        return "huggingface", model_id


def create_client(
    model_id: str,
    checkpoint_path: Optional[str] = None,
    attn_implementation: Optional[str] = None,
    max_retries: int = 3,
    reasoning_effort: Optional[str] = None,
    enable_thinking: bool = False,
    no_think_prefill: bool = False,
) -> BaseModelClient:
    """
    Create appropriate model client based on model_id.

    Args:
        model_id: Model identifier (with optional "api/" prefix for API models)
        checkpoint_path: Path to LoRA checkpoint (HuggingFace only)
        attn_implementation: Attention implementation (HuggingFace only)
        max_retries: Max retry attempts (API only)
        reasoning_effort: Reasoning effort level (API only, GPT-5 models)
        enable_thinking: Enable thinking mode for Qwen3 models (HuggingFace only)
        no_think_prefill: Prefill empty <think></think> for thinking models whose
            template ignores enable_thinking, e.g. II-Medical (HuggingFace only)

    Returns:
        Configured model client

    Raises:
        ValueError: If API model with checkpoint_path, or invalid configuration
    """
    backend, model_name = parse_model_id(model_id)

    if backend == "api":
        if checkpoint_path:
            raise ValueError(
                "Cannot use checkpoint_path with API models. "
                "API models don't support LoRA adapters."
            )
        # Lazy import to avoid loading openai when not needed
        from .openai_client import OpenAIClient
        return OpenAIClient(
            model=model_name,
            max_retries=max_retries,
            reasoning_effort=reasoning_effort,
        )
    else:
        # Lazy import to avoid loading torch/transformers/peft when not needed
        from .huggingface import HuggingFaceClient
        return HuggingFaceClient(
            model_id=model_name,
            checkpoint_path=checkpoint_path,
            attn_implementation=attn_implementation,
            enable_thinking=enable_thinking,
            no_think_prefill=no_think_prefill,
        )
