#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

LOGDIR="${1:-$RESULTS_ROOT}"
PORT="${PORT:-6006}"
exec "$PYTHON" -m tensorboard.main --logdir "$LOGDIR" --bind_all --port "$PORT"
