#!/bin/bash
#SBATCH --job-name=llm_gen_metabench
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
#
# MetaBench track: prepare data, then generate for metakg_mcqa and pathbank_qa.
# One model per array index, from scripts/llm/models.tsv (track=metabench).
#
#   sbatch scripts/llm/eval/gen_metabench.sh

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/llm/env.sh" || exit 1
TSV="$ROOT/scripts/llm/models.tsv"

read_model_row "$TSV" metabench "${SLURM_ARRAY_TASK_ID:-0}" || exit 1

export INSTRUCT_DATA_DIR="$ROOT/data/llm/metabench"
OUTPUT_DIR="results/llm/responses/metabench"
mkdir -p "$OUTPUT_DIR"

echo "[INFO] data       = $INSTRUCT_DATA_DIR"
echo "[INFO] output_dir = $OUTPUT_DIR"
nvidia-smi
echo ""

ARGS="--model_id $MODEL_ID --output_dir $OUTPUT_DIR --save_every 10"
[ -n "$ADAPTER" ] && ARGS="$ARGS --checkpoint_path $ADAPTER"

echo "[1/3] Preparing MetaBench data (both tasks)..."
python src/llm/evaluation/prepare_metabench.py || exit 1

echo "[2/3] Generating metakg_mcqa..."
python src/llm/evaluation/generate_responses.py $ARGS --tasks metakg_mcqa || exit 1

echo "[3/3] Generating pathbank_qa (max_new_tokens=768)..."
python src/llm/evaluation/generate_responses.py $ARGS --tasks pathbank_qa --max_new_tokens 768 || exit 1

echo "============================================"
echo "Done: $MODEL_DIR   End: $(date)"
echo "============================================"
