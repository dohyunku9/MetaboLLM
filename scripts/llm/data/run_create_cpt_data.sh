#!/bin/bash
#SBATCH --job-name=llm_cpt_data
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err

# Regenerates data/llm/cpt/*.jsonl from data/metabolite_db/*.parquet.
# Pure local transform (templates + cleaning) — no API, no Qdrant. CPU only.
# Only needed if you want to rebuild the corpus; the jsonl files are already committed.

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/llm/env.sh" || exit 1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

echo "============================================"
echo "Generating CPT corpus | Start: $(date)"
echo "============================================"

python src/llm/data/cpt/create_cpt_data.py
if [ $? -ne 0 ]; then
  echo "[ERROR] CPT data generation failed"; exit 1
fi

echo "============================================"
echo "CPT data generation completed! End: $(date)"
echo "============================================"
