#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 STAGE2_CHECKPOINT [OUTPUT_DIR]" >&2
  echo "Env: SPLIT=train|val START_EPISODE=0 N_EPISODES=10" >&2
  exit 2
fi
CHECKPOINT="$1"
OUTPUT="${2:-$RESULTS_ROOT/pusht/train}"
require_file "$CHECKPOINT"

exec "$PYTHON" /root/nano-world-model/scripts/mask/eval_pusht.py "$CHECKPOINT" \
  --output_dir "$OUTPUT" --n_episodes "${N_EPISODES:-10}" \
  --split "${SPLIT:-train}" --start_episode "${START_EPISODE:-0}" \
  --max_steps "${MAX_STEPS:-246}" --actions_per_replan "${ACTIONS_PER_REPLAN:-8}" \
  --success_coverage_threshold "${SUCCESS_COVERAGE_THRESHOLD:-0.8}" --seed "${SEED:-42}"
