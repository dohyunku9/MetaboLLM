#!/bin/bash
#SBATCH --job-name=gin_case1_llm
#SBATCH --partition=gpu-h200
#SBATCH --constraint="H200"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err

# GIN (proposed method), case 1 preprocessing, RAG ablation data (noadapter / noadapter_norag / norag):
# 5-fold CV, edges 100-500, seeds 0-19, with covariates.

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/env.sh" || exit 1
mkdir -p results/gin/case1

export TMPDIR=/tmp

# --- hyperparameters (best case1 config) ---
HIDDEN_DIM=96
NUM_LAYERS=2
DROPOUT=0.5
LR=6e-4
READOUT_DIM=32
EPOCHS=50
BATCH_SIZE=8
WEIGHT_DECAY=1e-2
MAX_GRAD_NORM=1.0
ETA_MIN=1e-6

N_FOLDS=5
USE_COVARIATES=True
NUM_EDGES_LIST=(100 200 300 400 500)
SEED_START=0
SEED_END=19

echo "============================================"
echo "case1 llm ablation | folds=${N_FOLDS} | edges=${NUM_EDGES_LIST[*]} | seeds=${SEED_START}-${SEED_END} | cov=${USE_COVARIATES}"
echo "Start: $(date)"
echo "============================================"
nvidia-smi
echo ""

for NUM_EDGES in "${NUM_EDGES_LIST[@]}"; do
  DATA_SETTINGS=(
    "case1/embedding_topk_noadapter_${NUM_EDGES}"
    "case1/embedding_topk_noadapter_norag_${NUM_EDGES}"
    "case1/embedding_topk_norag_${NUM_EDGES}"
  )

  SAVE_DIR="results/gin/case1/models/e${NUM_EDGES}_llm_5fold"
  PART_FILE="results/gin/case1/e${NUM_EDGES}_llm_5fold.json"

  for SEED in $(seq $SEED_START $SEED_END); do
    echo "--- case1 llm edges=${NUM_EDGES} seed=${SEED} ---"
    python src/models/gin/train.py \
      --case 1 \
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
      --n_folds "$N_FOLDS" \
      --use_covariates "$USE_COVARIATES" \
      --result_save_path "$PART_FILE" \
      --result_config_id "config_1" \
      --result_seed "$SEED"
  done
done

echo "============================================"
echo "case1 llm ablation completed! End: $(date)"
echo "============================================"
