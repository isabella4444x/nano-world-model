#!/usr/bin/env bash
set -euo pipefail
cd /root/nano-world-model

# Explicit full-data training entry point. This overrides the small-data default
# in conf/env/pusht.yaml.
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} /root/miniconda3/envs/dino_wm/bin/python src/dinofeat_training/train.py \
  --config-name train.yaml \
  env=pusht \
  frameskip=5 \
  num_hist=3 \
  env.dataset.n_rollout=null \
  training.epochs=${EPOCHS:-100} \
  training.batch_size=${BATCH_SIZE:-8} \
  env.num_workers=${NUM_WORKERS:-8} \
  training.save_every_x_batch=${SAVE_EVERY_X_BATCH:-1000} \
  training.log_every_x_batch=${LOG_EVERY_X_BATCH:-100} \
  debug=${DEBUG:-false}
