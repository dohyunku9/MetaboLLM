"""Base classes for model clients."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GenerationResult:
    """Result from model generation."""

    response: str
    usage: Optional[Dict[str, int]] = None
    generation_time_sec: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class BaseModelClient(ABC):
    """Abstract base class for model clients."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model name for identification."""
        pass

    @property
    @abstractmethod
    def backend(self) -> str:
        """Return the backend identifier (e.g., 'huggingface', 'api')."""
        pass

    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        assistant_prefix: Optional[str] = None,
    ) -> GenerationResult:
        """
        Generate a response for the given messages.

        Args:
            messages: List of message dicts with 'role' and 'content'
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0 = greedy)
            assistant_prefix: Text to prefill at the start of the assistant
                response. The model continues generation after this prefix.
                The prefix is NOT included in the returned response.

        Returns:
            GenerationResult with response and optional metadata
        """
        pass

    def close(self) -> None:
        """Clean up resources. Override if needed."""
        pass
