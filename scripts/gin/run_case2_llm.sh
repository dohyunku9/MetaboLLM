#!/bin/bash
#SBATCH --job-name=gin_case2_llm
#SBATCH --partition=gpu-h200
#SBATCH --constraint="H200"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err

# GIN (proposed method), case 2 preprocessing, RAG ablation data (noadapter / noadapter_norag / norag):
# 80/20 holdout, edges 100, seeds 0-19, with covariates.

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/env.sh" || exit 1
mkdir -p results/gin/case2

export TMPDIR=/tmp

# --- hyperparameters (best case2 config) ---
HIDDEN_DIM=80
NUM_LAYERS=3
DROPOUT=0.75
LR=2e-4
READOUT_DIM=56
EPOCHS=50
BATCH_SIZE=16
WEIGHT_DECAY=8e-3
MAX_GRAD_NORM=1.0
ETA_MIN=1e-6

USE_COVARIATES=True
NUM_EDGES_LIST=(100)
SEED_START=0
SEED_END=19

echo "============================================"
echo "case2 llm ablation | holdout 80/20 | edges=${NUM_EDGES_LIST[*]} | seeds=${SEED_START}-${SEED_END} | cov=${USE_COVARIATES}"
echo "Start: $(date)"
echo "============================================"
nvidia-smi
echo ""

for NUM_EDGES in "${NUM_EDGES_LIST[@]}"; do
  DATA_SETTINGS=(
    "case2/embedding_topk_noadapter_${NUM_EDGES}"
    "case2/embedding_topk_noadapter_norag_${NUM_EDGES}"
    "case2/embedding_topk_norag_${NUM_EDGES}"
  )

  SAVE_DIR="results/gin/case2/models/e${NUM_EDGES}_llm_train80"
  PART_FILE="results/gin/case2/e${NUM_EDGES}_llm_train80.json"

  for SEED in $(seq $SEED_START $SEED_END); do
    echo "--- case2 llm edges=${NUM_EDGES} seed=${SEED} ---"
    python src/models/gin/train.py \
      --case 2 \
      --data_base_dir data/graphs \
      --data_settings "${DATA_SETTINGS[@]}" \
      --save_dir "$SAVE_DIR" \
      --hidden_dim "$HIDDEN_DIM" \
      --num_gnn_layers "$NUM_LAYERS" \
      --dropout "$DROPOUT" \
      --readout_dim "$READOUT_DIM" \
      --epochs "$EPOCHS" \
      --batch_size "$BATCH_SIZE" \
      --lr "$LR" \
      --weight_decay "$WEIGHT_DECAY" \
      --max_grad_norm "$MAX_GRAD_NORM" \
      --seed "$SEED" \
      --eta_min "$ETA_MIN" \
      --n_folds 0.8 \
      --use_covariates "$USE_COVARIATES" \
      --result_save_path "$PART_FILE" \
      --result_config_id "config_1" \
      --result_seed "$SEED"
  done
done

echo "============================================"
echo "case2 llm ablation completed! End: $(date)"
echo "============================================"
