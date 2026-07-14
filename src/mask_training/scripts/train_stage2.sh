#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 /path/to/stage1/diffusion_pytorch_model.safetensors" >&2
  exit 2
fi
STAGE1_CKPT="$1"
CONFIG="${CONFIG:-$MASK_ROOT/configs/pusht/stage2_action.yaml}"
TRAIN_STEPS="${TRAIN_STEPS:-}"
require_file "$STAGE1_CKPT"
require_dir /root/nano-world-model/pretrained_ckpts/ltx-video/tokenizer
require_file /root/nano-world-model/data/converted_data/pusht_noise/mask_data/train/statistics.json

EXTRA=(--model_path "$STAGE1_CKPT")
if [[ -n "$TRAIN_STEPS" ]]; then EXTRA+=(--train_steps "$TRAIN_STEPS"); fi
exec "$TORCHRUN" --standalone --nnodes=1 --nproc_per_node="${NGPU:-1}" \
  main.py --config_file "$CONFIG" "${EXTRA[@]}"
