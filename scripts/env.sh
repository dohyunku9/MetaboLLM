#!/bin/bash
# Shared environment for every job in this repo.
#
# Source it with an ABSOLUTE path -- never one derived from "$0". sbatch copies
# the batch script to a spool directory on the compute node, so inside a job "$0"
# is /var/lib/slurm/slurmd/job<ID>/slurm_script and a "$0"-relative path resolves
# to nothing:
#
#     source "${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}/scripts/env.sh" || exit 1
#
# Every value below can be overridden in .env (see .env.example) or exported
# before submission.

ROOT="${METABOLLM_ROOT:?set METABOLLM_ROOT to the repo root}"
export PYTHONPATH="$ROOT/src:$PYTHONPATH"
cd "$ROOT" || exit 1
mkdir -p logs

# Load .env if present; already-exported variables win.
if [ -f "$ROOT/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
fi

# Python environment. Point VENV_PATH at a virtualenv, or leave it empty to use
# whatever python is already on PATH (e.g. an activated conda environment).
if [ -n "${VENV_PATH:-}" ] && [ -f "$VENV_PATH/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV_PATH/bin/activate"
fi

# Caches. Keep them off the home volume: model weights are large.
SCRATCH="${SCRATCH_PATH:-$ROOT/.cache}"
export SCRATCH_PATH="$SCRATCH"
export TMPDIR="${TMPDIR:-$SCRATCH/tmp}"
export XDG_CACHE_HOME="$SCRATCH/.cache"
export HF_HOME="${HF_CACHE:-$SCRATCH/.cache/huggingface}"
export HF_HUB_CACHE="$HF_HOME"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TORCH_HOME="${TORCH_CACHE:-$SCRATCH/.cache/torch}"
export PIP_CACHE_DIR="$SCRATCH/.cache/pip"
# src/rag/config.py reads HF_CACHE and forces HF_HOME to it at import time.
export HF_CACHE="$HF_HOME"
export TORCH_CACHE="$TORCH_HOME"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$HF_DATASETS_CACHE" "$TORCH_HOME" "$PIP_CACHE_DIR"

# HF_HOME points away from ~/.cache/huggingface, so the gated base models
# (gemma, Llama) need an explicit token export.
export HF_TOKEN="${HF_TOKEN:-$(cat "${HF_TOKEN_FILE:-$HOME/.hf_token}" 2>/dev/null)}"

# Checkpoints and the Qdrant index live outside the repo.
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-$SCRATCH/metabollm/checkpoints}"
export CKPT_ROOT="${CKPT_ROOT:-$CHECKPOINT_DIR}"
export QDRANT_ROOT="${QDRANT_ROOT:-$SCRATCH/metabollm/qdrant}"

export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "============================================"
echo "Job ID:   ${SLURM_JOB_ID:-<none>}"
echo "Job Name: ${SLURM_JOB_NAME:-<none>}"
echo "Array ID: ${SLURM_ARRAY_TASK_ID:-<none>}"
echo "Node:     ${SLURMD_NODENAME:-$(hostname)}"
echo "Start:    $(date)"
echo "============================================"
