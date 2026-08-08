#!/bin/bash
#SBATCH --job-name=llm_instruct
#SBATCH --partition=gpu-h200
#SBATCH --constraint="H200"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err

# Stage 1b: instruction tuning (SFT) on chat-formatted data.
# Masked next-token prediction (assistant tokens only) over data/llm/instruct/.
# max_seq_length is 8192, hence the larger memory request than CPT.

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/llm/env.sh" || exit 1
mkdir -p "$CHECKPOINT_DIR/instruct"

# --- hyperparameters (defaults live in src/llm/configs/instruct.yaml) ---
MODEL_ID=Qwen/Qwen3-4B-Instruct-2507
LEARNING_RATE=2e-5
EPOCHS=3

# CPT adapter to initialize LoRA from. Leave empty to train SFT from the base model.
# Adapters trained on PSC live under .../metabolite-llm/checkpoints/cpt/ and can be
# reused directly, e.g.:
#   INIT_FROM=$CHECKPOINT_DIR/cpt/<cpt-run-name>
INIT_FROM=""

OVERRIDES="--model_id $MODEL_ID --learning_rate $LEARNING_RATE --epochs $EPOCHS"
if [ -n "$INIT_FROM" ]; then
  OVERRIDES="$OVERRIDES --init_from $INIT_FROM"
fi
# OVERRIDES="$OVERRIDES --use_qlora true"   # if OOM (requires bitsandbytes)

echo "============================================"
echo "SFT | model=${MODEL_ID} | lr=${LEARNING_RATE} | epochs=${EPOCHS}"
echo "init_from=${INIT_FROM:-<base model>}"
echo "Start: $(date)"
echo "============================================"
nvidia-smi
echo ""

python src/llm/run_instruct.py $OVERRIDES
if [ $? -ne 0 ]; then
  echo "[ERROR] SFT training failed"; exit 1
fi

echo "============================================"
echo "SFT completed! End: $(date)"
echo "============================================"
