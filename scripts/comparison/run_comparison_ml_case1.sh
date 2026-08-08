#!/bin/bash
#SBATCH --job-name=cmp_ml_c1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err

# ML comparison baseline, case1: 5-fold CV, single best config, seeds 0-19, covariates.
# Best config (already determined): n_select=250, step=0.1, n_components=4, cov=True.

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/env.sh" || exit 1
mkdir -p results/comparison/ml/case1

# Single-threaded (1 CPU).
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

CASE=1
N_FOLDS=5
DATA_SETTING="case1/embedding_topk_100"
USE_COVARIATES=True
N_SELECT=250
STEP=0.1
N_COMPONENTS=4
N_JOBS=1
SEED_START=0
SEED_END=19

RESULT_PATH="results/comparison/ml/case1/ml_5fold.json"

echo "==== ML case1 | n${N_SELECT}_s${STEP}_pls${N_COMPONENTS}_cov | seeds ${SEED_START}-${SEED_END} ===="
for SEED in $(seq $SEED_START $SEED_END); do
  echo "--- seed ${SEED} ---"
  python src/models/comparison/train_ml.py \
    --case "$CASE" \
    --data_base_dir data/graphs \
    --data_setting "$DATA_SETTING" \
    --n_folds "$N_FOLDS" \
    --n_select "$N_SELECT" \
    --step "$STEP" \
    --n_components "$N_COMPONENTS" \
    --use_covariates "$USE_COVARIATES" \
    --seed "$SEED" \
    --n_jobs "$N_JOBS" \
    --result_save_path "$RESULT_PATH" \
    --result_seed "$SEED"
done

echo "==== ML case1 done ===="
