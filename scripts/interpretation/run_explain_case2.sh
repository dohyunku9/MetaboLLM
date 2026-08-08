#!/bin/bash
#SBATCH --job-name=explain_case2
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

# GIN interpretation, case 2: GNNExplainer over an 80/20 holdout split
# (matches scripts/gin/run_case2.sh's --n_folds 0.8), seeds 0-19. Explanations
# are computed on the TRAIN split only (in-sample) -- not the held-out 20%
# test split -- since a single holdout has no out-of-fold coverage
# structure analogous to case1's 5-fold; the held-out 20% remains reserved
# purely for performance evaluation. embedding_topk_100 graph, best case2
# config (matches scripts/gin/run_case2.sh).

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/env.sh" || exit 1
mkdir -p results/gin/explain/case2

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

N_FOLDS=0.8
SEED_START=0
SEED_END=19
USE_COVARIATES=True
DATA_SETTING=case2/embedding_topk_100

echo "============================================"
echo "explain case2 | holdout=${N_FOLDS} | seeds=${SEED_START}-${SEED_END} | data=${DATA_SETTING} | cov=${USE_COVARIATES}"
echo "Start: $(date)"
echo "============================================"
nvidia-smi
echo ""

echo "--- [1/5] run_explainer.py (GIN training + GNNExplainer, seeds ${SEED_START}-${SEED_END}) ---"
for SEED in $(seq $SEED_START $SEED_END); do
  echo "--- case2 explain seed=${SEED} ---"
  python src/interpretation/run_explainer.py \
    --case 2 \
    --data_setting "$DATA_SETTING" \
    --n_folds "$N_FOLDS" \
    --seed "$SEED" \
    --hidden_dim "$HIDDEN_DIM" \
    --num_gnn_layers "$NUM_LAYERS" \
    --dropout "$DROPOUT" \
    --readout_dim "$READOUT_DIM" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --lr "$LR" \
    --weight_decay "$WEIGHT_DECAY" \
    --max_grad_norm "$MAX_GRAD_NORM" \
    --eta_min "$ETA_MIN" \
    --use_covariates "$USE_COVARIATES" \
    --result_dir "results/gin/explain/case2/seed_${SEED}"
done

echo "============================================"
echo "explain case2: GIN + GNNExplainer completed for all seeds! End: $(date)"
echo "============================================"

echo ""
echo "--- [2/5] aggregate_seed_explanations.py (cross-seed averaging) ---"
python src/interpretation/aggregate_seed_explanations.py \
  --case 2 \
  --result_dir "results/gin/explain/case2" \
  --seed_start "$SEED_START" \
  --seed_end "$SEED_END"

echo ""
echo "--- [3/5] analyze_explanations.py (top-20 edges) ---"
python src/interpretation/analyze_explanations.py --case 2

echo ""
echo "--- [4/5] pathway_enrichment.py ---"
python src/interpretation/pathway_enrichment.py --case 2

echo ""
echo "--- [5/5] precision_k_curve.py ---"
python src/interpretation/precision_k_curve.py --case 2

echo "============================================"
echo "explain case2 full pipeline completed (20 seeds)! End: $(date)"
echo "============================================"
