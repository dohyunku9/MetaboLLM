#!/bin/bash
#SBATCH --job-name=llm_cpt
#SBATCH --partition=gpu-h200
#SBATCH --constraint="H200"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err

# Stage 1a: continued pretraining (CPT) on plain-text metabolite corpus.
# Full next-token prediction over data/llm/cpt/*.jsonl, LoRA adapter output.

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/llm/env.sh" || exit 1
mkdir -p "$CHECKPOINT_DIR/cpt"

# --- hyperparameters (defaults live in src/llm/configs/cpt.yaml) ---
MODEL_ID=Qwen/Qwen3-4B-Instruct-2507
LEARNING_RATE=3e-5
EPOCHS=2

OVERRIDES="--model_id $MODEL_ID --learning_rate $LEARNING_RATE --epochs $EPOCHS"
# 8B models need a smaller micro-batch and gradient checkpointing:
# OVERRIDES="$OVERRIDES --batch_size 2 --grad_accum 8 --gradient_checkpointing true"
# Enable 4-bit quantization if OOM (requires bitsandbytes):
# OVERRIDES="$OVERRIDES --use_qlora true"

echo "============================================"
echo "CPT | model=${MODEL_ID} | lr=${LEARNING_RATE} | epochs=${EPOCHS}"
echo "Start: $(date)"
echo "============================================"
nvidia-smi
echo ""

python src/llm/run_cpt.py $OVERRIDES
if [ $? -ne 0 ]; then
  echo "[ERROR] CPT training failed"; exit 1
fi

echo "============================================"
echo "CPT completed! End: $(date)"
echo "============================================"
