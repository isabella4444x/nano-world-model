#!/usr/bin/env bash
set -euo pipefail
cd /root/nano-world-model

# Open-loop trained-model prediction eval, no planner:
# sample dataset trajectory -> feed GT dataset actions to the world model ->
# compare predicted latent features with GT future features. RGB prediction video
# is produced only when the checkpoint has a decoder.
args=(
  --ckpt-base-path "${CKPT_BASE_PATH:-/root/nano-world-model/data/results/dinofeat_training}"
  --model-name "${MODEL_NAME:-/root/nano-world-model/data/results/dinofeat_training/outputs/2026-07-13/10-39-39}"
  --model-epoch "${MODEL_EPOCH:-latest}"
  --split "${SPLIT:-valid}"
  --n-samples "${N_SAMPLES:-5}"
  --horizon "${HORIZON:-5}"
  --seed "${SEED:-0}"
  --output-dir "${OUTPUT_DIR:-/root/nano-world-model/data/results/dinofeat_training/predict_outputs}"
  --dataset-dir "${DATASET_DIR:-/root/nano-world-model/data/dino_wm_data}"
)

if [[ -n "${N_ROLLOUT:-}" ]]; then
  args+=(--n-rollout "${N_ROLLOUT}")
fi

if [[ -n "${TRAJ_IDX:-}" ]]; then
  args+=(--traj-idx "${TRAJ_IDX}")
fi
if [[ -n "${OFFSET:-}" ]]; then
  args+=(--offset "${OFFSET}")
fi

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} /root/miniconda3/envs/dino_wm/bin/python \
  src/dinofeat_training/eval_prediction.py "${args[@]}"
