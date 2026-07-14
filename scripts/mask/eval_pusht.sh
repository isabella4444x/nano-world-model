#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 STAGE2_CHECKPOINT [OUTPUT_DIR]" >&2
  exit 2
fi
CHECKPOINT="$1"
OUTPUT="${2:-$RESULTS_ROOT/pusht/eval}"
require_file "$CHECKPOINT"

exec "$PYTHON" /root/nano-world-model/scripts/mask/eval_pusht.py "$CHECKPOINT" \
  --output_dir "$OUTPUT" --n_episodes "${N_EPISODES:-10}" \
  --max_steps "${MAX_STEPS:-246}" --actions_per_replan "${ACTIONS_PER_REPLAN:-8}" \
  --seed "${SEED:-42}"
