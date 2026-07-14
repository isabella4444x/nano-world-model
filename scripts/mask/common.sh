#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/root/nano-world-model}"
MASK_ROOT="$REPO_ROOT/src/mask_training"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO_ROOT/data/results/mask_training}"
CONDA_ENV="${CONDA_ENV:-mwm}"
TORCHRUN="${TORCHRUN:-/root/miniconda3/envs/$CONDA_ENV/bin/torchrun}"
PYTHON="${PYTHON:-/root/miniconda3/envs/$CONDA_ENV/bin/python}"

export PYTHONPATH="$REPO_ROOT/src:$MASK_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

require_file() { [[ -f "$1" ]] || { echo "Missing file: $1" >&2; exit 2; }; }
require_dir() { [[ -d "$1" ]] || { echo "Missing directory: $1" >&2; exit 2; }; }
mkdir -p "$RESULTS_ROOT"
cd "$MASK_ROOT"
