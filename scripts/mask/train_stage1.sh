#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

CONFIG="${CONFIG:-$MASK_ROOT/configs/pusht/stage1_mask.yaml}"
TRAIN_STEPS="${TRAIN_STEPS:-}"
require_file /root/nano-world-model/pretrained_ckpts/GE_base_fast_v0.1.safetensors
require_dir /root/nano-world-model/pretrained_ckpts/ltx-video/tokenizer
require_file /root/nano-world-model/data/converted_data/pusht_noise/mask_data/train/statistics.json

EXTRA=()
[[ -n "$TRAIN_STEPS" ]] && EXTRA+=(--train_steps "$TRAIN_STEPS")
exec "$TORCHRUN" --standalone --nnodes=1 --nproc_per_node="${NGPU:-1}" \
  main.py --config_file "$CONFIG" "${EXTRA[@]}"
