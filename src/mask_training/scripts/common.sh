#!/usr/bin/env bash
set -euo pipefail

MASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/root/miniconda3/envs/mwm/bin/python}"
TORCHRUN="${TORCHRUN:-/root/miniconda3/envs/mwm/bin/torchrun}"

cd "$MASK_ROOT"
export PYTHONPATH="$MASK_ROOT:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "Missing required file: $1" >&2
    exit 2
  fi
}

require_dir() {
  if [[ ! -d "$1" ]]; then
    echo "Missing required directory: $1" >&2
    exit 2
  fi
}
