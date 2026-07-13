#!/usr/bin/env bash
set -euo pipefail
cd /root/nano-world-model

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} /root/miniconda3/envs/dino_wm/bin/python src/dinofeat_training/train.py \
  --config-name train.yaml \
  env=pusht \
  frameskip=5 \
  num_hist=3 \
  env.dataset.n_rollout=${N_ROLLOUT:-100} \
  training.epochs=${EPOCHS:-50} \
  training.batch_size=${BATCH_SIZE:-8} \
  env.num_workers=${NUM_WORKERS:-8} \
  training.save_every_x_batch=${SAVE_EVERY_X_BATCH:-500} \
  training.log_every_x_batch=${LOG_EVERY_X_BATCH:-20} \
  debug=${DEBUG:-false}
