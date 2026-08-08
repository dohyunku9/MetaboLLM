"""OpenAI API client for evaluation."""

import os
import time
from typing import Dict, List, Optional

import openai
from openai import OpenAI

from .base import BaseModelClient, GenerationResult


class OpenAIClient(BaseModelClient):
    """Client for OpenAI API models (GPT-5, GPT-5-mini, etc.)."""

    def __init__(
        self,
        model: str,
        max_retries: int = 3,
        reasoning_effort: Optional[str] = None,
    ):
        """
        Initialize OpenAI API client.

        Args:
            model: OpenAI model name (e.g., 'gpt-5-mini-2025-08-07')
            max_retries: Maximum retry attempts for API calls
            reasoning_effort: Reasoning effort level ('low', 'medium', 'high') or None

        Raises:
            ValueError: If OPENAI_API_KEY environment variable is not set
        """
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError(
                "OPENAI_API_KEY environment variable is not set. "
                "Set it in your .env file or export it in your shell."
            )

        self._model = model
        self._max_retries = max_retries
        self._reasoning_effort = reasoning_effort
        self._client = OpenAI(max_retries=max_retries)

        print(f"Initialized OpenAI client")
        print(f"  - Model: {model}")
        print(f"  - Max retries: {max_retries}")
        print(f"  - Reasoning effort: {reasoning_effort or 'auto'}")

    @property
    def model_name(self) -> str:
        """Return the model name for identification."""
        return self._model

    @property
    def backend(self) -> str:
        """Return the backend identifier."""
        return "api"

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        assistant_prefix: Optional[str] = None,
    ) -> GenerationResult:
        """
        Generate a response using the OpenAI API.

        Args:
            messages: List of message dicts with 'role' and 'content'
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (ignored for GPT-5 models)
            assistant_prefix: Ignored for API models (not supported by OpenAI API)

        Returns:
            GenerationResult with response, usage, and generation time

        Raises:
            openai.APIConnectionError: Connection issues
            openai.RateLimitError: Rate limit exceeded
            openai.APIStatusError: Other API errors
        """
        start_time = time.time()

        # Prepare messages (exclude assistant message for generation)
        prompt_messages = [m for m in messages if m["role"] != "assistant"]

        # Build API request kwargs
        # Note: max_completion_tokens not set to use model's default max
        # (GPT-5 reasoning tokens + output tokens can exceed typical limits)
        api_kwargs = {
            "model": self._model,
            "messages": prompt_messages,
        }

        # GPT-5 models don't support custom temperature
        if not self._model.startswith("gpt-5"):
            api_kwargs["temperature"] = temperature

        # Add reasoning effort if specified
        if self._reasoning_effort:
            api_kwargs["reasoning_effort"] = self._reasoning_effort

        try:
            response = self._client.chat.completions.create(**api_kwargs)

            generation_time = round(time.time() - start_time, 3)

            return GenerationResult(
                response=response.choices[0].message.content,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                },
                generation_time_sec=generation_time,
            )

        except openai.APIConnectionError as e:
            print(f"  API Connection error: {e}")
            raise
        except openai.RateLimitError as e:
            print(f"  Rate limit error: {e}")
            raise
        except openai.APIStatusError as e:
            print(f"  API error: {e.status_code} - {e.message}")
            raise

    def close(self) -> None:
        """Clean up client resources."""
        if hasattr(self, "_client") and self._client is not None:
            self._client.close()
            self._client = None
