#!/bin/bash
# Environment for the LLM jobs (training, data generation, evaluation): the
# shared setup plus the model-table helpers.
#
# Source it with an ABSOLUTE path -- see scripts/env.sh for why:
#
#     source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/llm/env.sh" || exit 1

source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/env.sh" || exit 1


# read_model_row <models.tsv> <arm-filter> <index>
#   Selects the <index>-th data row (0-based) whose `track` column matches the
#   filter, and exports ARM, FAMILY, MODEL_ID, ADAPTER, QDRANT_SLOT, MODEL_DIR.
#   Comment lines (#) and blank lines are skipped.
read_model_row() {
  local tsv="$1" track="$2" idx="$3"
  local row
  row=$(grep -v '^\s*#' "$tsv" | grep -v '^\s*$' | awk -F'\t' -v t="$track" '$1==t' | sed -n "$((idx+1))p")
  if [ -z "$row" ]; then
    echo "[ERROR] no row for track='$track' index=$idx in $tsv" >&2
    return 1
  fi
  IFS=$'\t' read -r _TRACK ARM FAMILY MODEL_ID ADAPTER QDRANT_SLOT <<< "$row"
  # "-" means "not applicable / base model"
  [ "$ADAPTER" = "-" ] && ADAPTER=""
  [ "$QDRANT_SLOT" = "-" ] && QDRANT_SLOT=""
  # Expand $CKPT_ROOT written literally in the table (Hub repo ids pass through)
  ADAPTER=$(eval echo "$ADAPTER")
  if [ -n "$ADAPTER" ]; then
    MODEL_DIR="$(basename "$ADAPTER")"
  else
    MODEL_DIR="base__${MODEL_ID//\//_}"
  fi
  export ARM FAMILY MODEL_ID ADAPTER QDRANT_SLOT MODEL_DIR
  echo "[row] track=$_TRACK arm=$ARM family=$FAMILY"
  echo "      model_id=$MODEL_ID"
  echo "      adapter=${ADAPTER:-<none, base model>}"
  echo "      model_dir=$MODEL_DIR"
  [ -n "$QDRANT_SLOT" ] && echo "      qdrant_slot=$QDRANT_SLOT"
  return 0
}

# count_model_rows <models.tsv> <track>  -> number of rows, for --array=0-(N-1)
count_model_rows() {
  grep -v '^\s*#' "$1" | grep -v '^\s*$' | awk -F'\t' -v t="$2" '$1==t' | wc -l
}
