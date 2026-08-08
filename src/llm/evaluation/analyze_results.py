"""
Analyze evaluation results for a single model.

Computes all metrics (MCQA accuracy, short answer accuracy, BERTScore, ROUGE, BLEU)
and saves per-model results to the metrics/ directory.

Usage:
    # Analyze a single model
    python src/llm/evaluation/analyze_results.py --model base_Qwen_Qwen3-4B-Instruct-2507

    # Custom paths (e.g., prefilled variant)
    python src/llm/evaluation/analyze_results.py \
        --model base_Qwen_Qwen3-4B-Instruct-2507 \
        --results_dir results/llm/responses/prefilled \
        --output_dir results/llm/metrics/prefilled

Requirements:
    pip install bert-score rouge-score nltk
"""

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from dotenv import load_dotenv

# Load environment and set HF cache BEFORE importing bert_score
load_dotenv()
HF_CACHE = os.getenv("HF_CACHE")
if HF_CACHE:
    os.environ["HF_HOME"] = HF_CACHE

from bert_score import score as bert_score
from rouge_score import rouge_scorer
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from llm.evaluation.utils import (
    extract_formula,
    infer_variant_from_path,
    normalize_formula,
    strip_thinking,
)

# Set NLTK data path to HF_CACHE (avoid storing in home directory)
if HF_CACHE:
    nltk_data_path = os.path.join(HF_CACHE, "nltk_data")
    os.makedirs(nltk_data_path, exist_ok=True)
    nltk.data.path.insert(0, nltk_data_path)

# Download punkt tokenizer for BLEU (quiet mode)
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True, download_dir=nltk_data_path if HF_CACHE else None)


# =============================================================================
# Configuration
# =============================================================================

LONG_TASKS = [
    "metabolite_description",
    "enzyme_description",
    "pathway_description",
    # Benchmark task names, as published in MetaboLLM/MetaboLLM-Benchmark.
    "structure_poor_metabolite_description",
    "structure_rich_metabolite_description",
    # The same two prompts under the names the rag and ablation tracks emit:
    # generate_descriptions.py writes task_name "description_rag" /
    # "description_no_rag" and run_eval.py:ABLATION_LINKS keys off them, so
    # dropping these would silently skip long-form scoring for those tracks.
    "description_no_rag",
    "description_rag",
]

MCQA_SHORT_TASKS = [
    "class_from_metabolite_mcqa",
    "class_from_reaction_mcqa",
    "metabolite_from_class_mcqa",
    "reaction_from_class_mcqa",
    "formula_to_name_mcqa",
    "metabolite_to_pathway_mcqa",
    "name_to_formula_mcqa",
    "name_to_formula_short",
    "pathway_to_metabolite_mcqa",
    "metabolite_reaction_mcqa",
    "reaction_enzyme_mcqa",
    "reaction_enzyme_pair_mcqa",
]


# =============================================================================
# MCQA Analysis Functions
# =============================================================================

def extract_mcqa_answer(response: str) -> Optional[str]:
    """
    Extract MCQA answer letter from response.

    Handles formats (in priority order):
    - "Answer: A", "answer is: **A**", "correct answer: B" - verbose patterns
    - A. text, B) text - letter at start followed by separator and text
    - (A), (a) - parentheses
    - [A], [a] - brackets
    - A., A), A: - letter with trailing separator only
    - A, a - plain single letter
    - **A** - bold letter in verbose response (fallback)
    """
    resp = strip_thinking(response)
    resp_lower = resp.lower()

    # 1. "answer is: X" / "correct answer is **X**" / "correct name is A" (verbose)
    match = re.search(r'(?:correct\s+)?(?:answer|name|choice)\s*(?:is)?[:\s]*\**([a-d])\**', resp_lower)
    if match:
        return match.group(1)

    # 2. Starts with letter + separator + text: "B. Carbohydrates", "A) text"
    match = re.match(r'([a-d])[):.]+\s', resp_lower)
    if match:
        return match.group(1)

    # 2b. Bare letter followed by newline (letter is answer, rest is explanation)
    match = re.match(r'([a-d])\s*\n', resp_lower)
    if match:
        return match.group(1)

    # 3. Parentheses: (a), (A)
    match = re.search(r'\(([a-d])\)', resp_lower)
    if match:
        return match.group(1)

    # 4. Brackets: [a], [A]
    match = re.search(r'\[([a-d])\]', resp_lower)
    if match:
        return match.group(1)

    # 5. Letter + separator only (no trailing text): "A.", "B)", "C:"
    match = re.match(r'([a-d])[):.]+\s*$', resp_lower)
    if match:
        return match.group(1)

    # 6. Single letter only
    match = re.match(r'([a-d])$', resp_lower)
    if match:
        return match.group(1)

    # 7. Fallback: bold letter **X** in verbose response
    match = re.search(r'\*\*([a-d])[):.]*\*\*', resp_lower)
    if match:
        return match.group(1)

    # 8a. [Fix 3] Bold letter at very start of response: "**C. text", "**A. (..."
    match = re.match(r'\*\*([a-d])[):.]\s', resp_lower)
    if match:
        return match.group(1)

    # 8. [Fix 2] Bold letter + separator + text (any non-whitespace after space)
    # Covers: "**A. Nucleic acids**", "**B. (methyl)glyoxal**", "**C. \"reaction\"**"
    match = re.search(r'\*\*([a-d])[):.]\s+\S', resp_lower)
    if match:
        return match.group(1)

    # 9. "is: **A" / "is **A" pattern (e.g., "The correct enzyme is: **A. text**")
    match = re.search(r'\bis[:\s]+\*\*([a-d])', resp_lower)
    if match:
        return match.group(1)

    # 11. Letter+sep at very end of string, preceded by space or colon
    #     e.g. "no output, only the letter) D." / "single letter only): D."
    match = re.search(r'(?<=[:\s])([a-d])[):.]\s*$', resp_lower)
    if match:
        return match.group(1)

    # 10. \boxed{...} — if content is a single letter, return directly; otherwise
    #     match class name against option text in original response
    match = re.search(r'\\boxed\{([^}]+)\}', resp)
    if match:
        boxed = match.group(1).strip().lower()
        # [Fix 1] \boxed{D} → letter itself
        if re.fullmatch(r'[a-d]', boxed):
            return boxed
        for letter in 'abcd':
            option_pat = re.compile(
                rf'{letter}[):.]\s*\**{re.escape(boxed)}\**', re.IGNORECASE
            )
            if option_pat.search(response):
                return letter

    return None


def normalize_mcqa_ground_truth(gt: str) -> str:
    """
    Normalize ground truth to single letter.

    Handles: (a), [a], a), a:, a., a
    """
    gt_lower = gt.strip().lower()
    match = re.search(r'[(\[]?([a-d])[)\]:.]*', gt_lower)
    if match:
        return match.group(1)
    return gt_lower


def analyze_mcqa(filepath: Path) -> Dict:
    """Analyze MCQA task results. Returns total, correct, accuracy, extracted, extraction_rate."""
    correct = 0
    total = 0
    extracted = 0

    with open(filepath, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            total += 1

            gt = data["ground_truth"]
            resp = data["llm_response"]

            gt_letter = normalize_mcqa_ground_truth(gt)
            pred_letter = extract_mcqa_answer(resp)

            if pred_letter is not None:
                extracted += 1
            if pred_letter == gt_letter:
                correct += 1

    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total * 100, 2) if total > 0 else 0,
        "extracted": extracted,
        "extraction_rate": round(extracted / total * 100, 2) if total > 0 else 0,
    }


def analyze_short_answer(filepath: Path) -> Dict:
    """Analyze short answer task results. Returns total, correct, accuracy, extracted, extraction_rate."""
    exact_match = 0
    total = 0
    n_extracted = 0

    with open(filepath, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            total += 1

            gt = data["ground_truth"].strip()
            resp = strip_thinking(data["llm_response"])

            norm_gt = normalize_formula(gt)
            norm_resp = normalize_formula(resp)
            is_correct = (norm_resp == norm_gt)

            extracted_formula = extract_formula(resp)
            if extracted_formula is not None or norm_resp == norm_gt:
                n_extracted += 1

            if not is_correct and extracted_formula:
                is_correct = (normalize_formula(extracted_formula) == norm_gt)

            if is_correct:
                exact_match += 1

    return {
        "total": total,
        "correct": exact_match,
        "accuracy": round(exact_match / total * 100, 2) if total > 0 else 0,
        "extracted": n_extracted,
        "extraction_rate": round(n_extracted / total * 100, 2) if total > 0 else 0,
    }


# =============================================================================
# Long Answer Analysis Functions
# =============================================================================

def analyze_long_answer(filepath: Path, verbose: bool = True) -> Dict:
    """
    Analyze long answer task using BERTScore, ROUGE, and BLEU.

    Reads (ground_truth, llm_response) pairs from `filepath` and delegates to
    `score_long_answer`. Returns dict with all metrics (BERTScore, ROUGE-1/2/L, BLEU-1/2).
    """
    gts = []
    responses = []

    with open(filepath, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            gts.append(data["ground_truth"])
            responses.append(strip_thinking(data["llm_response"]))

    return score_long_answer(gts, responses, verbose=verbose)


def score_long_answer(gts: list, responses: list, verbose: bool = True) -> Dict:
    """
    Compute BERTScore, ROUGE, and BLEU for parallel (ground_truth, response) lists.

    Split out of `analyze_long_answer` so callers that need a custom gt/response
    pairing (e.g. metabench pathbank_qa's duplicate-input reuse in
    analyze_metabench.py) can skip the file-reading step.
    """
    n_samples = len(gts)
    print(f"  Computing metrics for {n_samples} samples...")

    # BERTScore (uses GPU)
    print("    - BERTScore...")
    P, R, F1 = bert_score(
        responses, gts,
        lang="en",
        verbose=verbose,
        device="cuda",
    )

    # ROUGE
    print("    - ROUGE...")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge_results = [scorer.score(gt, resp) for gt, resp in zip(gts, responses)]

    # BLEU
    print("    - BLEU...")
    smoother = SmoothingFunction().method1
    bleu1_scores = []
    bleu2_scores = []

    for gt, resp in zip(gts, responses):
        ref_tokens = nltk.word_tokenize(gt.lower())
        hyp_tokens = nltk.word_tokenize(resp.lower())

        if not hyp_tokens:
            bleu1_scores.append(0.0)
            bleu2_scores.append(0.0)
            continue

        bleu1 = sentence_bleu(
            [ref_tokens], hyp_tokens,
            weights=(1, 0, 0, 0),
            smoothing_function=smoother
        )
        bleu2 = sentence_bleu(
            [ref_tokens], hyp_tokens,
            weights=(0.5, 0.5, 0, 0),
            smoothing_function=smoother
        )
        bleu1_scores.append(bleu1)
        bleu2_scores.append(bleu2)

    return {
        "total": n_samples,
        "bertscore_precision": round(P.mean().item() * 100, 2),
        "bertscore_recall": round(R.mean().item() * 100, 2),
        "bertscore_f1": round(F1.mean().item() * 100, 2),
        "rouge1_precision": round(sum(s["rouge1"].precision for s in rouge_results) / n_samples * 100, 2),
        "rouge1_recall": round(sum(s["rouge1"].recall for s in rouge_results) / n_samples * 100, 2),
        "rouge1_f1": round(sum(s["rouge1"].fmeasure for s in rouge_results) / n_samples * 100, 2),
        "rouge2_precision": round(sum(s["rouge2"].precision for s in rouge_results) / n_samples * 100, 2),
        "rouge2_recall": round(sum(s["rouge2"].recall for s in rouge_results) / n_samples * 100, 2),
        "rouge2_f1": round(sum(s["rouge2"].fmeasure for s in rouge_results) / n_samples * 100, 2),
        "rougeL_precision": round(sum(s["rougeL"].precision for s in rouge_results) / n_samples * 100, 2),
        "rougeL_recall": round(sum(s["rougeL"].recall for s in rouge_results) / n_samples * 100, 2),
        "rougeL_f1": round(sum(s["rougeL"].fmeasure for s in rouge_results) / n_samples * 100, 2),
        "bleu1": round(sum(bleu1_scores) / n_samples * 100, 2),
        "bleu2": round(sum(bleu2_scores) / n_samples * 100, 2),
    }


# =============================================================================
# Task Classification
# =============================================================================

def get_task_type(task_name: str) -> str:
    """Determine task type from task name."""
    if task_name in LONG_TASKS:
        return "long"
    elif "mcqa" in task_name:
        return "mcqa"
    elif "short" in task_name:
        return "short"
    else:
        return "other"


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Analyze evaluation results for a single model"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model directory name (e.g., base_Qwen_Qwen3-4B-Instruct-2507)",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results/llm/responses/simple",
        help="Directory containing model result subdirectories",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/llm/metrics/simple",
        help="Directory to save per-model metrics JSON",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if metrics file already exists (default: skip existing)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="mcqa_short",
        choices=["mcqa_short", "all"],
        help="Metric computation mode (default: mcqa_short)",
    )
    parser.add_argument(
        "--on_incomplete",
        type=str,
        default="skip",
        choices=["skip", "fail", "allow_partial"],
        help="Behavior when expected tasks are missing (default: skip)",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    model_dir = results_dir / args.model

    if not model_dir.exists():
        print(f"Error: Model directory not found: {model_dir}")
        return

    # Skip if metrics file already exists (unless --force)
    output_dir = Path(args.output_dir)
    output_path = output_dir / f"{args.model}.json"
    if output_path.exists() and not args.force:
        print(f"Skipping {args.model}: metrics already exist at {output_path}")
        print("Use --force to re-run.")
        return

    expected_tasks = sorted(MCQA_SHORT_TASKS) if args.mode == "mcqa_short" else []
    found_tasks = sorted(p.stem for p in model_dir.glob("*.jsonl"))
    missing_tasks = sorted([t for t in expected_tasks if t not in set(found_tasks)])
    is_complete = len(missing_tasks) == 0 if expected_tasks else True

    if missing_tasks:
        print(
            f"Warning: {args.model} is incomplete. Missing {len(missing_tasks)} task(s): "
            f"{', '.join(missing_tasks)}"
        )
        if args.on_incomplete == "skip":
            print("Skipping metrics generation due to --on_incomplete skip.")
            return
        if args.on_incomplete == "fail":
            raise SystemExit("Failing due to incomplete tasks and --on_incomplete fail.")

    print(f"Analyzing {args.model}...")

    mcqa_short_results = {}
    long_results = {}

    for jsonl_file in sorted(model_dir.glob("*.jsonl")):
        task_name = jsonl_file.stem
        task_type = get_task_type(task_name)

        if args.mode == "mcqa_short" and task_name not in MCQA_SHORT_TASKS:
            continue

        if task_type == "mcqa":
            print(f"  [mcqa] {task_name}")
            mcqa_short_results[task_name] = analyze_mcqa(jsonl_file)
        elif task_type == "short":
            print(f"  [short] {task_name}")
            mcqa_short_results[task_name] = analyze_short_answer(jsonl_file)
        elif task_type == "long" and args.mode == "all":
            print(f"  [long] {task_name}")
            long_results[task_name] = analyze_long_answer(jsonl_file)

    # Save metrics
    output_dir.mkdir(parents=True, exist_ok=True)

    output = {
        "generated_at": datetime.now().isoformat(),
        "model_dir": args.model,
        "variant": infer_variant_from_path(str(results_dir)),
        "mode": args.mode,
        "is_complete": is_complete,
        "expected_tasks": expected_tasks,
        "found_tasks": found_tasks,
        "missing_tasks": missing_tasks,
        "mcqa_short": mcqa_short_results,
        "long": long_results,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nMetrics saved to: {output_path}")
    print(f"  mcqa_short tasks: {len(mcqa_short_results)}")
    print(f"  long tasks: {len(long_results)}")


if __name__ == "__main__":
    main()
