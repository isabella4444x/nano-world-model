#!/usr/bin/env bash
set -euo pipefail
cd /root/nano-world-model

# Plan with a concrete nano-trained PushT run by default.
# MODEL_EPOCH=latest resolves to checkpoints/model_latest.pth inside this run dir.
# Override MODEL_NAME only when you intentionally want another run directory.
export MODEL_NAME=${MODEL_NAME:-/root/nano-world-model/data/results/dinofeat_training/outputs/2026-07-13/10-39-39}
export MODEL_EPOCH=${MODEL_EPOCH:-latest}
export DATASET_DIR=${DATASET_DIR:-/root/nano-world-model/data/dino_wm_data}

# Stronger author-ckpt-validated MPC(CEM) settings:
# goal_source=dset, goal_H=5, num_samples=300, topk=30, opt_steps=30.
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} /root/miniconda3/envs/dino_wm/bin/python src/dinofeat_training/plan.py \
  --config-name plan_pusht.yaml \
  model_name=${MODEL_NAME} \
  model_epoch=${MODEL_EPOCH} \
  n_evals=${N_EVALS:-1} \
  goal_source=${GOAL_SOURCE:-dset} \
  goal_H=${GOAL_H:-5} \
  n_plot_samples=${N_PLOT_SAMPLES:-1} \
  debug_dset_init=${DEBUG_DSET_INIT:-false} \
  planner.max_iter=${MAX_ITER:-1} \
  planner.n_taken_actions=${N_TAKEN_ACTIONS:-5} \
  planner.sub_planner.num_samples=${NUM_SAMPLES:-300} \
  planner.sub_planner.topk=${TOPK:-30} \
  planner.sub_planner.opt_steps=${OPT_STEPS:-30} \
  planner.sub_planner.eval_every=${EVAL_EVERY:-30}
