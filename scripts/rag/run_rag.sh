#!/bin/bash
#SBATCH --job-name=rag_pipeline
#SBATCH --partition=gpu-h200,gpu-h100,gpu-a100,gpu-l40s
#SBATCH --constraint="A100|H100|H200"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-gpu=40G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --array=1-8

# Stage (1): RAG description generation. 8-way array, one data chunk per task.
# Each task writes data/rag_results/case${CASE}/${ARM}/rag_results_${FILE_IDX}.parquet.
# Merge the shards afterwards with:
#     python src/rag/build_final_input_df.py --case $CASE --version $ARM
# then regenerate graphs with: python src/graphs/run_generate.py --case $CASE

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/env.sh" || exit 1

# ============================================
# WHAT TO RUN
# ============================================
CASE=1                      # 1 or 2

# --- ablation arm: uncomment exactly ONE of the four lines below ------------
#
#   ARM               adapter  RAG   feeds the graphs at data/graphs/case${CASE}/
#   ---------------   -------  ----  ------------------------------------------
#   baseline             O      O    embedding_topk_${EDGES}
#   noadapter            X      O    embedding_topk_noadapter_${EDGES}
#   norag                O      X    embedding_topk_norag_${EDGES}
#   noadapter_norag      X      X    embedding_topk_noadapter_norag_${EDGES}
#
# Only the three non-baseline names are load-bearing: they appear verbatim in
# data/graphs/*/embedding_topk_{arm}_* and in the DATA_SETTINGS of
# scripts/gin/run_case{1,2}_llm.sh. Renaming them breaks both.

ARM="baseline";          ADAPTER_PATH="MetaboLLM/MetaboLLM-Qwen3-4B"; USE_RAG="true"
# ARM="noadapter";         ADAPTER_PATH="";                             USE_RAG="true"
# ARM="norag";             ADAPTER_PATH="MetaboLLM/MetaboLLM-Qwen3-4B"; USE_RAG="false"
# ARM="noadapter_norag";   ADAPTER_PATH="";                             USE_RAG="false"

# The adapter is pulled from the Hub, so no local checkpoint tree is needed.
# RAGConfig.resolve_adapter() accepts a Hub repo id, an absolute path, or a path
# under CHECKPOINT_BASE_DIR.

# ============================================
# ARRAY TASK -> DATA CHUNK + QDRANT SLOT
# ============================================
SLOT=$SLURM_ARRAY_TASK_ID

# Both cases have exactly 8 data chunks. SLOT may exceed 8 (raise --array) to run
# several variants concurrently; each SLOT still gets its own Qdrant slot and its
# own output file, so map SLOT back onto the 8 chunks by remainder.
FILE_IDX=$(( (SLOT - 1) % 8 + 1 ))

# Qdrant takes a filesystem lock on its storage dir, so concurrent array tasks
# MUST NOT share one index. Each task gets its own slot under QDRANT_ROOT
# (~3.9GB each); build them with src/llm/data/qdrant/qdrant_generator.py.
export QDRANT_DIR="${QDRANT_ROOT}/qdrant_storage_slot${SLOT}"

case "$CASE" in
  1) INPUT_FILE="data/dataset/case1/Emory_metabolite_dataset${FILE_IDX}.parquet" ;;
  2) INPUT_FILE="data/dataset/case2/mtbls136_dataset${FILE_IDX}.parquet" ;;
  *) echo "ERROR: CASE must be 1 or 2, got '$CASE'"; exit 1 ;;
esac
OUTPUT_FILE="data/rag_results/case${CASE}/${ARM}/rag_results_${FILE_IDX}.parquet"

if [ ! -f "$INPUT_FILE" ]; then
  echo "ERROR: input not found: $INPUT_FILE"; exit 1
fi
if [ ! -d "$QDRANT_DIR" ]; then
  echo "ERROR: Qdrant slot not found: $QDRANT_DIR"; exit 1
fi
mkdir -p "$(dirname "$OUTPUT_FILE")"

# ============================================
# PIPELINE PARAMETERS
# ============================================
MAX_REACTION_METABOLITES=5
MAX_REACTIONS_PER_METABOLITE=5
MAX_PATHWAYS=4
METABOLITES_PER_PATHWAY=2
BIO_WEIGHT=0.5
CHEM_WEIGHT=0.5
DUPLICATE_THRESHOLD=0.98
CHECKPOINT_EVERY=10

echo "============================================"
echo "Job ID: $SLURM_JOB_ID | Array: $SLURM_ARRAY_JOB_ID / $SLURM_ARRAY_TASK_ID"
echo "Node: $SLURMD_NODENAME | Start: $(date)"
echo "--------------------------------------------"
echo "case=${CASE} arm=${ARM} slot=${SLOT} chunk=${FILE_IDX}"
echo "Input:   $INPUT_FILE"
echo "Output:  $OUTPUT_FILE"
echo "Qdrant:  $QDRANT_DIR"
echo "Adapter: ${ADAPTER_PATH:-<none, base model>}${ADAPTER_PATH:+  (Hugging Face Hub)}"
echo "RAG enabled: $USE_RAG"
echo "============================================"
nvidia-smi
echo ""

CMD="python src/rag/generate_descriptions.py \
    --input $INPUT_FILE \
    --output $OUTPUT_FILE \
    --max-reaction-metabolites $MAX_REACTION_METABOLITES \
    --max-reactions-per-metabolite $MAX_REACTIONS_PER_METABOLITE \
    --max-pathways $MAX_PATHWAYS \
    --metabolites-per-pathway $METABOLITES_PER_PATHWAY \
    --bio-weight $BIO_WEIGHT \
    --chem-weight $CHEM_WEIGHT \
    --duplicate-threshold $DUPLICATE_THRESHOLD \
    --checkpoint-every $CHECKPOINT_EVERY \
    --temperature 0 \
    --quiet"

if [ -n "$ADAPTER_PATH" ]; then
  CMD="$CMD --adapter-path $ADAPTER_PATH"
fi
if [ "$USE_RAG" = "false" ]; then
  CMD="$CMD --no-rag"
fi

eval $CMD || exit 1

echo ""
echo "============================================"
echo "Task ${SLURM_ARRAY_TASK_ID} completed at: $(date)"
echo "============================================"
