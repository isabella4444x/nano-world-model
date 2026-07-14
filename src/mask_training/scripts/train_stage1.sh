#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

CONFIG="${CONFIG:-$MASK_ROOT/configs/pusht/stage1_mask.yaml}"
GE_BASE="${GE_BASE:-/root/nano-world-model/pretrained_ckpts/GE_base_fast_v0.1.safetensors}"
LTX_DIR="${LTX_DIR:-/root/nano-world-model/pretrained_ckpts/ltx-video}"
TRAIN_STEPS="${TRAIN_STEPS:-}"

require_file "$GE_BASE"
require_dir "$LTX_DIR/tokenizer"
require_dir "$LTX_DIR/text_encoder"
require_dir "$LTX_DIR/vae"
require_file /root/nano-world-model/data/converted_data/pusht_noise/mask_data/train/statistics.json

EXTRA=(--model_path "$GE_BASE")
if [[ -n "$TRAIN_STEPS" ]]; then EXTRA+=(--train_steps "$TRAIN_STEPS"); fi
exec "$TORCHRUN" --standalone --nnodes=1 --nproc_per_node="${NGPU:-1}" \
  main.py --config_file "$CONFIG" "${EXTRA[@]}"
