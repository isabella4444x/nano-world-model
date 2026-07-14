#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 CHECKPOINT [stage1|stage2] [OUTPUT_DIR]" >&2
  exit 2
fi
CHECKPOINT="$1"
STAGE="${2:-stage2}"
OUTPUT="${3:-$RESULTS_ROOT/pusht/inference/$STAGE}"
CONFIG="$MASK_ROOT/configs/pusht/stage2_action.yaml"
[[ "$STAGE" == "stage1" ]] && CONFIG="$MASK_ROOT/configs/pusht/stage1_mask.yaml"
require_file "$CHECKPOINT"

exec "$TORCHRUN" --standalone --nnodes=1 --nproc_per_node=1 main.py \
  --runner_class_path runner/ge_inferencer.py --runner_class Inferencer \
  --config_file "$CONFIG" --mode infer --checkpoint_path "$CHECKPOINT" \
  --output_path "$OUTPUT" --n_validation "${N_VALIDATION:-1}" \
  --n_chunk_action "${N_CHUNK_ACTION:-1}" --domain_name pusht
