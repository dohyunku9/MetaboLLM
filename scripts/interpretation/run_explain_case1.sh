#!/bin/bash
#SBATCH --job-name=explain_case1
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

# GIN interpretation, case 1: GNNExplainer over 5-fold CV, seeds 0-19,
# out-of-fold explanation on validation folds (each seed's own 20-seed
# averaged onto the case-root by aggregate_seed_explanations.py).
# embedding_topk_200 graph, best case1 config (matches scripts/gin/run_case1.sh).

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/env.sh" || exit 1
mkdir -p results/gin/explain/case1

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
SEED_START=0
SEED_END=19
USE_COVARIATES=True
DATA_SETTING=case1/embedding_topk_200

echo "============================================"
echo "explain case1 | folds=${N_FOLDS} | seeds=${SEED_START}-${SEED_END} | data=${DATA_SETTING} | cov=${USE_COVARIATES}"
echo "Start: $(date)"
echo "============================================"
nvidia-smi
echo ""

echo "--- [1/5] run_explainer.py (GIN training + GNNExplainer, seeds ${SEED_START}-${SEED_END}) ---"
for SEED in $(seq $SEED_START $SEED_END); do
  echo "--- case1 explain seed=${SEED} ---"
  python src/interpretation/run_explainer.py \
    --case 1 \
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
    --result_dir "results/gin/explain/case1/seed_${SEED}"
done

echo "============================================"
echo "explain case1: GIN + GNNExplainer completed for all seeds! End: $(date)"
echo "============================================"

echo ""
echo "--- [2/5] aggregate_seed_explanations.py (cross-seed averaging) ---"
python src/interpretation/aggregate_seed_explanations.py \
  --case 1 \
  --result_dir "results/gin/explain/case1" \
  --seed_start "$SEED_START" \
  --seed_end "$SEED_END"

echo ""
echo "--- [3/5] analyze_explanations.py (top-20 edges) ---"
python src/interpretation/analyze_explanations.py --case 1

echo ""
echo "--- [4/5] pathway_enrichment.py ---"
python src/interpretation/pathway_enrichment.py --case 1

echo ""
echo "--- [5/5] precision_k_curve.py ---"
python src/interpretation/precision_k_curve.py --case 1

echo "============================================"
echo "explain case1 full pipeline completed (20 seeds)! End: $(date)"
echo "============================================"
