"""HuggingFace model client for evaluation."""

import time
from typing import Dict, List, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .base import BaseModelClient, GenerationResult


class HuggingFaceClient(BaseModelClient):
    """Client for HuggingFace models (base or LoRA fine-tuned)."""

    def __init__(
        self,
        model_id: str,
        checkpoint_path: Optional[str] = None,
        attn_implementation: Optional[str] = None,
        enable_thinking: bool = False,
        no_think_prefill: bool = False,
    ):
        """
        Initialize HuggingFace client.

        Args:
            model_id: HuggingFace model ID (e.g., 'Qwen/Qwen3-4B-Instruct')
            checkpoint_path: Path to LoRA checkpoint (None = base model)
            attn_implementation: Attention implementation to use (None = auto)
            enable_thinking: Enable thinking mode for Qwen3 models (default: False)
            no_think_prefill: For thinking models whose chat template ignores
                enable_thinking (e.g. II-Medical): prefill an empty <think></think>
                block so the model skips reasoning and answers directly. Only takes
                effect when the rendered prompt has no think block. (default: False)
        """
        self._model_id = model_id
        self._checkpoint_path = checkpoint_path
        self._attn_implementation = attn_implementation
        self._enable_thinking = enable_thinking
        self._no_think_prefill = no_think_prefill

        self._model, self._tokenizer = self._load_model()

    @property
    def model_name(self) -> str:
        """Return the model name for identification."""
        return self._model_id

    @property
    def backend(self) -> str:
        """Return the backend identifier."""
        return "huggingface"

    @property
    def checkpoint_path(self) -> Optional[str]:
        """Return the checkpoint path if using LoRA."""
        return self._checkpoint_path

    def _load_model(self) -> tuple:
        """Load model and tokenizer."""
        print(f"Loading tokenizer: {self._model_id}")
        tokenizer = AutoTokenizer.from_pretrained(
            self._model_id,
            trust_remote_code=True,
        )

        from llm.utils import setup_pad_token
        setup_pad_token(tokenizer)

        print(f"Loading model: {self._model_id}")
        print(f"  - Attention: {self._attn_implementation or 'auto'}")

        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": torch.bfloat16,
            "device_map": "auto",
        }
        if self._attn_implementation:
            model_kwargs["attn_implementation"] = self._attn_implementation

        model = AutoModelForCausalLM.from_pretrained(self._model_id, **model_kwargs)

        if self._checkpoint_path:
            print(f"Loading LoRA adapter from: {self._checkpoint_path}")
            model = PeftModel.from_pretrained(model, self._checkpoint_path)
            print("Merging LoRA adapters into base model for faster inference...")
            model = model.merge_and_unload()

        model.eval()
        print(f"Model loaded on: {next(model.parameters()).device}")

        return model, tokenizer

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
                response (appended after chat template's generation prompt).

        Returns:
            GenerationResult with response and generation time
        """
        start_time = time.time()

        # Prepare prompt (exclude assistant message for generation)
        prompt_messages = [m for m in messages if m["role"] != "assistant"]

        text = self._tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self._enable_thinking,
        )

        if self._no_think_prefill and not self._enable_thinking and "<think>" not in text:
            # Template ignored enable_thinking (e.g. II-Medical) -> prefill an empty,
            # closed think block so the model skips reasoning and answers directly.
            text += "<think>\n\n</think>\n\n"

        if assistant_prefix:
            text += assistant_prefix

        inputs = self._tokenizer(text, return_tensors="pt").to(self._model.device)

        # Determine sampling strategy
        do_sample = temperature > 0

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if do_sample else None,
                do_sample=do_sample,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )

        # Decode only the new tokens
        response = self._tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        generation_time = round(time.time() - start_time, 3)

        return GenerationResult(
            response=response,
            generation_time_sec=generation_time,
        )

    def close(self) -> None:
        """Clean up model resources."""
        if hasattr(self, "_model") and self._model is not None:
            del self._model
            self._model = None
        if hasattr(self, "_tokenizer") and self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
