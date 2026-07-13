#!/usr/bin/env bash
set -euo pipefail
cd /root/nano-world-model

# Plan with a concrete nano-trained PushT run by default.
# MODEL_EPOCH=latest resolves to checkpoints/model_latest.pth inside this run dir.
# Override MODEL_NAME only when you intentionally want another run directory.
export MODEL_NAME=${MODEL_NAME:-/root/nano-world-model/data/results/dinofeat_training/outputs/2026-07-13/16-17-18}
export MODEL_EPOCH=${MODEL_EPOCH:-latest}
export DATASET_DIR=${DATASET_DIR:-/root/nano-world-model/data/dino_wm_data}

# MPC(CEM) settings. The 128/16 default fits the current 24GB GPU;
# use NUM_SAMPLES=300 TOPK=30 on a larger GPU to match the author config.
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} /root/miniconda3/envs/dino_wm/bin/python src/dinofeat_training/plan.py \
  --config-name plan_pusht.yaml \
  model_name=${MODEL_NAME} \
  model_epoch=${MODEL_EPOCH} \
  n_evals=${N_EVALS:-1} \
  goal_source=${GOAL_SOURCE:-dset} \
  goal_H=${GOAL_H:-5} \
  n_plot_samples=${N_PLOT_SAMPLES:-1} \
  debug_dset_init=${DEBUG_DSET_INIT:-false} \
  goal_split=${GOAL_SPLIT:-val} \
  goal_n_rollout=${GOAL_N_ROLLOUT:-100} \
  goal_traj_idx=${GOAL_TRAJ_IDX:-null} \
  goal_offset=${GOAL_OFFSET:-null} \
  planner.max_iter=${MAX_ITER:-null} \
  planner.n_taken_actions=${N_TAKEN_ACTIONS:-5} \
  planner.sub_planner.num_samples=${NUM_SAMPLES:-128} \
  planner.sub_planner.topk=${TOPK:-16} \
  planner.sub_planner.opt_steps=${OPT_STEPS:-30} \
  planner.sub_planner.eval_every=${EVAL_EVERY:-1}
