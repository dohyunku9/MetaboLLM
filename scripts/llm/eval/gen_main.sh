#!/bin/bash
#SBATCH --job-name=llm_gen_main
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-gpu=64G
#SBATCH --time=8:00:00
#SBATCH --array=0-16
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# Main track: generate responses over the task suite, one model per array index.
# The per-model deltas live in scripts/llm/models.tsv (track=main).
#
#   sbatch scripts/llm/eval/gen_main.sh                 # all 17
#   sbatch --array=16 scripts/llm/eval/gen_main.sh      # only MetaboLLM-Qwen3-4B
#   sbatch --array=13-16 scripts/llm/eval/gen_main.sh   # the instruct arm
#
# Resume is the default: re-submitting skips already-generated samples.

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/llm/env.sh" || exit 1
TSV="$ROOT/scripts/llm/models.tsv"

read_model_row "$TSV" main "${SLURM_ARRAY_TASK_ID:-0}" || exit 1

export INSTRUCT_DATA_DIR="$ROOT/data/llm/instruct"
OUTPUT_DIR="results/llm/responses/main"
mkdir -p "$OUTPUT_DIR"

echo "[INFO] data       = $INSTRUCT_DATA_DIR"
echo "[INFO] output_dir = $OUTPUT_DIR"
nvidia-smi
echo ""

ARGS="--model_id $MODEL_ID --output_dir $OUTPUT_DIR --save_every 10"
[ -n "$ADAPTER" ] && ARGS="$ARGS --checkpoint_path $ADAPTER"

python src/llm/evaluation/generate_responses.py $ARGS
if [ $? -ne 0 ]; then
  echo "[ERROR] generation failed for $MODEL_DIR"; exit 1
fi

echo "============================================"
echo "Done: $MODEL_DIR   End: $(date)"
ls -1 "$OUTPUT_DIR/$MODEL_DIR"/*.jsonl 2>/dev/null | wc -l | xargs echo "  task files:"
echo "============================================"
