#!/usr/bin/env bash
set -euo pipefail

HF="${HF:-/root/miniconda3/envs/mwm/bin/hf}"
DEST="${DEST:-/root/nano-world-model/pretrained_ckpts}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
mkdir -p "$DEST/ltx-video"

"$HF" download agibot-world/Genie-Envisioner GE_base_fast_v0.1.safetensors \
  --local-dir "$DEST"
"$HF" download Lightricks/LTX-Video \
  --include 'tokenizer/*' 'text_encoder/*' 'vae/*' model_index.json \
  --local-dir "$DEST/ltx-video"

echo "Checkpoints prepared under $DEST"
