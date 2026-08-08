#!/bin/bash
#SBATCH --job-name=llm_gen_ablation
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-gpu=64G
#SBATCH --time=8:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#
# Description ablation: 2 input drivers x 2 retrieval toggles x 2 adapter states.
# The 8 cells live in scripts/llm/ablation.tsv (Qdrant slots 16-23).
#
# The retrieval depth below is the setting the reported numbers were produced
# with -- do not change it without re-running every cell.
#
#   sbatch scripts/llm/eval/gen_ablation.sh
#   bash scripts/llm/eval/score.sh ablation     # after all 8 finish

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/llm/env.sh" || exit 1
TSV="$ROOT/scripts/llm/ablation.tsv"

IDX="${SLURM_ARRAY_TASK_ID:-0}"
ROW=$(grep -v '^\s*#' "$TSV" | grep -v '^\s*$' | sed -n "$((IDX+1))p")
if [ -z "$ROW" ]; then echo "[ERROR] no ablation row at index $IDX"; exit 1; fi
IFS=$'\t' read -r INPUT_FILE USE_RAG ADAPTER_PATH QDRANT_SLOT <<< "$ROW"
[ "$ADAPTER_PATH" = "-" ] && ADAPTER_PATH=""
ADAPTER_PATH=$(eval echo "$ADAPTER_PATH")

export QDRANT_DIR="$QDRANT_ROOT/qdrant_storage_slot${QDRANT_SLOT}"
if [ ! -d "$QDRANT_DIR" ]; then echo "[ERROR] Qdrant slot not found: $QDRANT_DIR"; exit 1; fi
if [ ! -f "$INPUT_FILE" ]; then
  echo "[ERROR] Input file not found: $INPUT_FILE"
  echo "        Fetch it first: python src/llm/data/fetch_data.py --subset sft"
  exit 1
fi

# Output name: <input-base>_<rag|no_rag>_<adapter|no_adapter>.jsonl
# This exact naming is what run_eval.py's ABLATION_LINKS maps into model dirs.
OUTPUT_DIR="results/llm/responses/ablation"
mkdir -p "$OUTPUT_DIR"
BASE="$(basename "$INPUT_FILE" .jsonl)"; BASE="${BASE%_metabolite_description}"
if [ "$USE_RAG" = "true" ]; then RAG_TOKEN="rag"; else RAG_TOKEN="no_rag"; fi
if [ -n "$ADAPTER_PATH" ]; then ADAPTER_TOKEN="adapter"; else ADAPTER_TOKEN="no_adapter"; fi
OUTPUT_JSONL="${OUTPUT_DIR}/${BASE}_${RAG_TOKEN}_${ADAPTER_TOKEN}.jsonl"

# Retrieval depth -- the values the reported numbers were produced with
MAX_REACTION_METABOLITES=3
MAX_REACTIONS_PER_METABOLITE=5
MAX_PATHWAYS=3
METABOLITES_PER_PATHWAY=1
BIO_WEIGHT=0.5
CHEM_WEIGHT=0.5
DUPLICATE_THRESHOLD=0.98

echo "[INFO] input   = $INPUT_FILE"
echo "[INFO] use_rag = $USE_RAG"
echo "[INFO] adapter = ${ADAPTER_PATH:-<none, base Qwen3-4B>}"
echo "[INFO] qdrant  = $QDRANT_DIR"
echo "[INFO] output  = $OUTPUT_JSONL"
nvidia-smi
echo ""

CMD="python src/rag/generate_descriptions.py \
    --input $INPUT_FILE \
    --jsonl-output $OUTPUT_JSONL \
    --output ${OUTPUT_JSONL%.jsonl}.parquet \
    --temperature 0 \
    --max-reaction-metabolites $MAX_REACTION_METABOLITES \
    --max-reactions-per-metabolite $MAX_REACTIONS_PER_METABOLITE \
    --max-pathways $MAX_PATHWAYS \
    --metabolites-per-pathway $METABOLITES_PER_PATHWAY \
    --bio-weight $BIO_WEIGHT \
    --chem-weight $CHEM_WEIGHT \
    --duplicate-threshold $DUPLICATE_THRESHOLD \
    --checkpoint-every 0 \
    --quiet"
[ -n "$ADAPTER_PATH" ] && CMD="$CMD --adapter-path $ADAPTER_PATH"
[ "$USE_RAG" = "false" ] && CMD="$CMD --no-rag"

eval $CMD || exit 1

echo "============================================"
echo "Done: $(basename "$OUTPUT_JSONL")   End: $(date)"
echo "============================================"
