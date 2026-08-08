#!/bin/bash
#SBATCH --job-name=llm_gen_rag
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-gpu=64G
#SBATCH --time=8:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#
# RAG track: retrieval-augmented description generation, 15 models.
# One model per array index; the per-model deltas live in scripts/llm/models.tsv
# (track=rag).
#
# Each array task needs its OWN Qdrant slot -- concurrent jobs sharing a slot
# corrupt the storage. Slots come from models.tsv: rag rows own 1-15, ablation
# owns 16-23.
#
#   sbatch scripts/llm/eval/gen_rag.sh
#   sbatch --array=0-7 scripts/llm/eval/gen_rag.sh   # base arm only
#
# Do NOT submit the same model twice concurrently: output jsonl is appended.

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/llm/env.sh" || exit 1
TSV="$ROOT/scripts/llm/models.tsv"

read_model_row "$TSV" rag "${SLURM_ARRAY_TASK_ID:-0}" || exit 1

if [ -z "$QDRANT_SLOT" ]; then
  echo "[ERROR] rag rows must define a qdrant_slot"; exit 1
fi
export QDRANT_DIR="$QDRANT_ROOT/qdrant_storage_slot${QDRANT_SLOT}"
if [ ! -d "$QDRANT_DIR" ]; then
  echo "[ERROR] Qdrant slot not found: $QDRANT_DIR"; exit 1
fi

OUT="results/llm/responses/rag/$MODEL_DIR"
mkdir -p "$OUT"

echo "[INFO] qdrant     = $QDRANT_DIR"
echo "[INFO] output_dir = $OUT"
nvidia-smi
echo ""

COMMON="--llm-model-name $MODEL_ID --temperature 0 --quiet"
[ -n "$ADAPTER" ] && COMMON="$COMMON --adapter-path $ADAPTER"

echo "[1/2] description_rag..."
python src/rag/generate_descriptions.py \
    --input data/llm/instruct/Description_generation/test/structure_rich_metabolite_description.jsonl \
    --jsonl-output "$OUT/description_rag.jsonl" \
    --output "$OUT/description_rag.parquet" \
    $COMMON || exit 1

echo "[2/2] description_no_rag..."
python src/rag/generate_descriptions.py \
    --input data/llm/instruct/Description_generation/test/structure_poor_metabolite_description.jsonl \
    --no-rag \
    --jsonl-output "$OUT/description_no_rag.jsonl" \
    --output "$OUT/description_no_rag.parquet" \
    $COMMON || exit 1

echo "============================================"
echo "Done: $MODEL_DIR   End: $(date)"
echo "============================================"
