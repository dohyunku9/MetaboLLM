#!/bin/bash
#SBATCH --job-name=llm_score
#SBATCH --partition=gpu-h200,gpu-h100,gpu-a100,gpu-l40s
#SBATCH --constraint="A100|H100|H200"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err
#
# Score generated responses and emit evaluation_results.xlsx per track.
# Replaces results/submit_eval.sh + submit_eval_metabench.sh.
#
# A GPU is needed: BERTScore (roberta-large) runs on cuda for the long tasks.
#
#   sbatch scripts/llm/eval/score.sh main
#   sbatch scripts/llm/eval/score.sh all              # main rag ablation metabench
#
# Can also be run directly (bash scripts/llm/eval/score.sh main) on a GPU node.

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/llm/env.sh" || exit 1

ARG="${1:-main}"
case "$ARG" in
  all) TRACKS="main rag ablation metabench" ;;
  main|rag|ablation|metabench) TRACKS="$ARG" ;;
  *) echo "Usage: $0 [main|rag|ablation|metabench|all]"; exit 1 ;;
esac

RESULTS_ROOT="results/llm"

echo "[INFO] tracks       = $TRACKS"
echo "[INFO] results_root = $RESULTS_ROOT"
nvidia-smi 2>/dev/null | head -12
echo ""

for t in $TRACKS; do
  echo "############################################"
  echo "### track: $t"
  echo "############################################"
  if [ "$t" = "metabench" ]; then
    python src/llm/evaluation/run_eval_metabench.py \
      --results_root "$RESULTS_ROOT" --force || exit 1
  else
    python src/llm/evaluation/run_eval.py \
      --track "$t" --results_root "$RESULTS_ROOT" --force || exit 1
  fi
done

echo "============================================"
echo "Scoring complete! End: $(date)"
find "$RESULTS_ROOT/summary" -name 'evaluation_results.xlsx' 2>/dev/null | sed 's/^/  /'
echo "============================================"
