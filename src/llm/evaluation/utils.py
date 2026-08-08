"""
Shared utilities for evaluation analysis scripts.
"""

import re
from typing import Dict, List, Optional

# Exact model_dir -> display name, for dirs that don't follow the base_/instruct_/
# cpt_/api_ prefix convention get_display_name() otherwise relies on. Checked first.
MODEL_NAME_OVERRIDES: Dict[str, str] = {
    "qwen3-instruct-20260211-185854-lr2e-5-qwen3-cpt-20260203-124525": "MetaboLLM-Qwen3-4B",
    # _extract_short_model_name capitalizes each hyphen-segment naively
    # ("medgemma" -> "Medgemma"), which doesn't match the "MedGemma" brand casing.
    "base__google_medgemma-1.5-4b-it": "MedGemma-1.5-4B",
}

# Display-name order used across every evaluation_results.xlsx sheet (main/rag/
# metabench). Names not in this list sort after it, alphabetically.
MODEL_ORDER: List[str] = [
    "MedGemma-1.5-4B",
    "FineMedLM-O1",
    "II-Medical-8B-1706",
    "Qwen2.5-Aloe-Beta-7B",
    "Meditron3-Qwen2.5-7B",
    "Llama-3.2-3B",
    "Gemma-3-4B",
    "Qwen3-4B",
    "Qwen3-8B",
    "CPT-Llama-3.2-3B",
    "CPT-Gemma-3-4B",
    "CPT-Qwen3-8B",
    "CPT-Qwen3-4B",
    "MetaboLLM-Llama-3.2-3B",
    "MetaboLLM-Gemma-3-4B",
    "MetaboLLM-Qwen3-8B",
    "MetaboLLM-Qwen3-4B",
]


def model_sort_key(display_name: str):
    """
    Sort key placing `display_name` by its MODEL_ORDER position; unknown names
    sort after all known ones, alphabetically among themselves.
    """
    if display_name in MODEL_ORDER:
        return (0, MODEL_ORDER.index(display_name), display_name)
    return (1, 0, display_name)


def strip_thinking(text: str) -> str:
    """
    Remove <think>...</think> blocks from model output.

    Handles both complete blocks and truncated ones (no closing tag).
    """
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    text = re.sub(r'<think>.*', '', text, flags=re.DOTALL)
    return text.strip()


def _extract_short_model_name(model_name: str) -> str:
    """
    Extract a short, readable model name from a directory name.

    Handles HuggingFace-style org_Model patterns:
        Qwen_Qwen3-4B-Instruct-2507 → Qwen3-4B
        google_gemma-3-4b-it → Gemma-3-4B
        meta-llama_Llama-3.2-3B-Instruct → Llama-3.2-3B
        Qwen_Qwen3-8B → Qwen3-8B
    """
    # Strip prefix (base__, instruct__, cpt__, api__)
    stripped = re.sub(r'^(?:base|instruct|cpt|api)__', '', model_name)
    # Remove timestamp suffix: __YYYYMMDD-HHMMSS(-N)
    stripped = re.sub(r'__\d{8}-\d{6}(?:-.+)?$', '', stripped)
    # Take the model part after org_ (e.g. "Qwen_Qwen3-4B..." → "Qwen3-4B...")
    if '_' in stripped:
        stripped = stripped.split('_', 1)[1]
    # Remove trailing version tags like -2507, -Instruct, -it
    stripped = re.sub(r'-Instruct(?:-\d+)?$', '', stripped)
    stripped = re.sub(r'-it$', '', stripped)
    # Capitalize first letter of each segment for readability
    # e.g. gemma-3-4b → Gemma-3-4B
    parts = stripped.split('-')
    result_parts = []
    for p in parts:
        if re.match(r'^\d+[bBmM]$', p):
            result_parts.append(p.upper())
        elif p and p[0].islower():
            result_parts.append(p.capitalize())
        else:
            result_parts.append(p)
    return '-'.join(result_parts)


def get_display_name(model_name: str) -> str:
    """
    Generate display name from model directory name.

    Examples:
        base__Qwen_Qwen3-4B-Instruct-2507 → "Qwen3-4B"
        base__google_gemma-3-4b-it → "Gemma-3-4B"
        base__meta-llama_Llama-3.2-3B-Instruct → "Llama-3.2-3B"
        base__Qwen_Qwen3-8B → "Qwen3-8B"
        instruct__Qwen_Qwen3-8B__20260217-191326 → "MetaboLLM-Qwen3-8B"
        instruct__google_gemma-3-4b-it__... → "MetaboLLM-Gemma-3-4B"
        cpt__google_gemma-3-4b-it__20260217-090203 → "CPT-Gemma-3-4B"
        api__gpt-5-mini-2025-08-07 → "GPT-5-mini"

    Dirs listed in MODEL_NAME_OVERRIDES (naming that doesn't follow the
    base_/instruct_/cpt_/api_ convention) are matched before any of the above.
    """
    if model_name in MODEL_NAME_OVERRIDES:
        return MODEL_NAME_OVERRIDES[model_name]

    short_name = _extract_short_model_name(model_name)

    if model_name.startswith("base_"):
        return short_name
    elif model_name.startswith("instruct_"):
        # Check for array suffix: __YYYYMMDD-HHMMSS-N
        suffix_match = re.search(r'__\d{8}-\d{6}-(.+)$', model_name)
        if suffix_match:
            return f"MetaboLLM-{short_name}-{suffix_match.group(1)}"
        return f"MetaboLLM-{short_name}"
    elif model_name.startswith("cpt_"):
        return f"CPT-{short_name}"
    elif model_name.startswith("api_"):
        # For API models, use raw name (e.g. "GPT-5-mini")
        raw = model_name.lstrip("api").lstrip("_")
        return raw.upper() if len(raw) <= 5 else raw
    else:
        return model_name[:30]


def infer_variant_from_path(path_str: str) -> str:
    """Infer evaluation variant name from a path string."""
    path_lower = path_str.lower()
    for variant in ["simple", "prefilled", "prompted"]:
        if f"/{variant}" in path_lower or path_lower.endswith(variant):
            return variant
    return "unknown"


def normalize_formula(text: str) -> str:
    """
    Normalize chemical formula for comparison.

    Handles:
    - Bold markers: **C6H8O7** → C6H8O7
    - LaTeX subscripts: C_{44}H_{80}O_4 → C44H80O4
    - Unicode subscripts: C₂₉H₄₄O₄ → C29H44O4
    - Spaces: "C6H10N O" → "C6H10NO"
    """
    text = text.replace('**', '')
    text = text.replace('$', '')
    # HTML subscripts: <sub>X</sub> → X
    text = re.sub(r'<sub>(.*?)</sub>', r'\1', text)
    # LaTeX subscripts: _{...} → content
    text = re.sub(r'_\{([^}]+)\}', r'\1', text)
    # Single LaTeX subscript: _X (digit)
    text = re.sub(r'_(\d)', r'\1', text)
    # Unicode subscripts → normal digits
    subscript_map = str.maketrans('₀₁₂₃₄₅₆₇₈₉', '0123456789')
    text = text.translate(subscript_map)
    text = text.replace(' ', '')
    return text.strip()


def extract_formula(text: str) -> Optional[str]:
    """
    Extract chemical formula from verbose text.

    Looks for patterns like C12H22O11, C6H8O7, C43H78O5P2, etc.
    """
    normalized = normalize_formula(text).upper()
    # C + digits + H + digits + optional (element + optional digits)+
    match = re.search(r'C\d+H\d+(?:[A-Z][a-z]?\d*)*', normalized)
    if match:
        return match.group(0)
    return None
