#!/bin/bash
#SBATCH --job-name=cmp_ft_c2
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

# FT-Transformer comparison baseline, case2: 80/20 holdout, FINAL single config, seeds 0-19, with covariates.

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/env.sh" || exit 1
mkdir -p results/comparison/ft/case2

export TMPDIR=/tmp

# --- hyperparameters (best case2 config: config_1, chosen from case2_v4 sweep, config c17) ---
D_MODEL=32
NUM_LAYERS=1
NUM_HEADS=2
DROPOUT=0.2
LR=1e-3
EPOCHS=50
BATCH_SIZE=16
WEIGHT_DECAY=1e-2
MAX_GRAD_NORM=1.0
ETA_MIN=1e-6

CASE=2
N_FOLDS=0.8
DATA_SETTING="case2/embedding_topk_100"
USE_COVARIATES=True
SEED_START=0
SEED_END=19

PART_FILE="results/comparison/ft/case2/ft_train80.json"

echo "============================================"
echo "FT case2 (final config_1) | holdout=${N_FOLDS} | seeds=${SEED_START}-${SEED_END} | cov=${USE_COVARIATES}"
echo "d_model=${D_MODEL} layers=${NUM_LAYERS} heads=${NUM_HEADS} dropout=${DROPOUT} lr=${LR}"
echo "Start: $(date)"
echo "============================================"
nvidia-smi
echo ""

for SEED in $(seq $SEED_START $SEED_END); do
  echo "--- FT case2 seed=${SEED} ---"
  python src/models/comparison/train_ft.py \
    --case "$CASE" \
    --data_base_dir data/graphs \
    --data_setting "$DATA_SETTING" \
    --n_folds "$N_FOLDS" \
    --d_model "$D_MODEL" \
    --num_layers "$NUM_LAYERS" \
    --num_heads "$NUM_HEADS" \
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
echo "FT case2 completed! End: $(date)"
echo "============================================"
