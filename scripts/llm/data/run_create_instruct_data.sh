#!/bin/bash
#SBATCH --job-name=llm_sft_data
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err

# Regenerates data/llm/instruct/** from data/metabolite_db/*.parquet.
# Steps 1-1..1-4 are pure local transforms (no API, no Qdrant). CPU only.
#
# NOT included here (external dependencies, run manually if ever needed):
#   src/llm/data/instruct/2_prepare_description_prompts.py  -> needs Qdrant index + GPU embeddings
#   src/llm/data/instruct/3_generate_descriptions.py        -> needs OPENAI_API_KEY
# Their output is published as the structure_rich/structure_poor tasks under
# data/llm/instruct/Description_generation/ and cannot be cheaply reproduced.
# Step 3 stages files under <dir>/description/response/{rag,no_rag}_{train,test}.jsonl;
# rename them into the benchmark layout -- rag -> structure_rich,
# no_rag -> structure_poor.

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/llm/env.sh" || exit 1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

echo "============================================"
echo "Generating instruct data | Start: $(date)"
echo "============================================"

for STEP in \
  src/llm/data/instruct/1-1_create_knowledge_data.py \
  src/llm/data/instruct/1-2_create_understanding_data.py \
  src/llm/data/instruct/1-3_create_class_identification_data.py \
  src/llm/data/instruct/1-4_create_relation_data.py
do
  echo ""
  echo "--- $STEP ---"
  python "$STEP"
  if [ $? -ne 0 ]; then
    echo "[ERROR] $STEP failed"; exit 1
  fi
done

echo "============================================"
echo "Instruct data generation completed! End: $(date)"
echo "============================================"
