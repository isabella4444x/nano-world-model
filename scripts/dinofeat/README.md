# DINO Feature Training Shortcuts

All scripts assume `/root/nano-world-model` and the `dino_wm` conda env.

## Quick smoke test

```bash
bash /root/nano-world-model/scripts/dinofeat/run_train_pusht_smoke.sh
```

Defaults: `N_ROLLOUT=10`, `EPOCHS=1`, `BATCH_SIZE=8`, `WANDB_MODE=disabled`.
Use this to verify imports, DINO GPU execution, data loading, checkpoint saves,
and validation without committing to a long run.

## Small-data overfit

```bash
bash /root/nano-world-model/scripts/dinofeat/run_train.sh
```

This delegates to `run_train_pusht_100_overfit.sh` and defaults to the first
100 train rollouts plus the first 100 validation rollouts. Override knobs with
environment variables:

```bash
N_ROLLOUT=100 EPOCHS=50 BATCH_SIZE=8 CUDA_VISIBLE_DEVICES=0 \
  bash /root/nano-world-model/scripts/dinofeat/run_train.sh
```

For an even smaller overfit check, use `N_ROLLOUT=10` or `N_ROLLOUT=20`.

## Full-data training

```bash
bash /root/nano-world-model/scripts/dinofeat/run_train_pusht_full.sh
```

This explicitly sets `env.dataset.n_rollout=null`, which uses all rollouts in
`/root/nano-world-model/data/dino_wm_data/pusht_noise`.

## Dataset planning eval

After a checkpoint exists, evaluate reachable dataset cases first:

```bash
MODEL_NAME=pusht MODEL_EPOCH=latest N_EVALS=5 GOAL_SOURCE=dset \
  bash /root/nano-world-model/scripts/dinofeat/run_plan_pusht_dset.sh
```

GT action replay sanity check:

```bash
DEBUG_DSET_INIT=true OPT_STEPS=0 N_EVALS=5 \
  bash /root/nano-world-model/scripts/dinofeat/run_plan_pusht_dset.sh
```
## Original PushT Planning Eval

This matches the original /root/dino_wm/conf/plan_pusht.yaml style: goal_source=dset and planner=mpc_cem.
It searches actions with the world model, then executes those actions in the real env.

```bash
MODEL_NAME=pusht MODEL_EPOCH=latest N_EVALS=5 GOAL_H=5   bash /root/nano-world-model/scripts/dinofeat/run_plan_pusht_original.sh
```

For the harder random-state setting:

```bash
GOAL_SOURCE=random_state bash /root/nano-world-model/scripts/dinofeat/run_plan_pusht_original.sh
```

## Open-loop Prediction Eval

This does not plan actions. It samples dataset trajectories and feeds the dataset actions into the trained world model.
It always writes feature metrics. It writes GT-left/pred-right RGB videos only if the checkpoint has a decoder.

```bash
MODEL_NAME=pusht MODEL_EPOCH=latest SPLIT=valid N_SAMPLES=5 HORIZON=5   bash /root/nano-world-model/scripts/dinofeat/run_eval_prediction_pusht.sh
```

