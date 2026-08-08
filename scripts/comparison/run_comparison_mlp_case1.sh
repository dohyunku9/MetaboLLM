#!/bin/bash
#SBATCH --job-name=cmp_mlp_c1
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

# MLP comparison baseline, case1: 5-fold CV, FINAL single config, seeds 0-19, with covariates.

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/env.sh" || exit 1
mkdir -p results/comparison/mlp/case1

export TMPDIR=/tmp

# --- hyperparameters (best case1 config: config_1) ---
HIDDEN_DIM=64
NUM_LAYERS=2
DROPOUT=0.3
LR=7e-4
EPOCHS=50
BATCH_SIZE=8
WEIGHT_DECAY=1e-2
MAX_GRAD_NORM=1.0
ETA_MIN=1e-6

CASE=1
N_FOLDS=5
DATA_SETTING="case1/embedding_topk_100"
USE_COVARIATES=True
SEED_START=0
SEED_END=19

PART_FILE="results/comparison/mlp/case1/mlp_5fold.json"

echo "============================================"
echo "MLP case1 (final config_1) | folds=${N_FOLDS} | seeds=${SEED_START}-${SEED_END} | cov=${USE_COVARIATES}"
echo "hidden=${HIDDEN_DIM} layers=${NUM_LAYERS} dropout=${DROPOUT} lr=${LR}"
echo "Start: $(date)"
echo "============================================"
nvidia-smi
echo ""

for SEED in $(seq $SEED_START $SEED_END); do
  echo "--- MLP case1 seed=${SEED} ---"
  python src/models/comparison/train_mlp.py \
    --case "$CASE" \
    --data_base_dir data/graphs \
    --data_setting "$DATA_SETTING" \
    --n_folds "$N_FOLDS" \
    --num_layers "$NUM_LAYERS" \
    --hidden_dim "$HIDDEN_DIM" \
    --dropout "$DROPOUT" \
    --lr "$LR" \
    --weight_decay "$WEIGHT_DECAY" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --max_grad_norm "$MAX_GRAD_NORM" \
    --eta_min "$ETA_MIN" \
    --use_covariates "$USE_COVARIATES" \
    --seed "$SEED" \
    --result_save_path "$PART_FILE" \
    --result_config_id "config_1" \
    --result_seed "$SEED"
done

echo "============================================"
echo "MLP case1 completed! End: $(date)"
echo "============================================"
