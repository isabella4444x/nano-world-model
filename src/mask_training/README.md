# PushT Mask World Model migration

This directory is a self-contained migration of the Mask World Model (MWM)
training/inference workflow into `nano-world-model`. It does not import code
from `/root/mask-world-model`; the required LTX transformer, action expert,
pipeline, trainer and utilities live below this directory.

## Pipeline and data contract

The original workflow has two stages:

1. **Stage 1 — mask dynamics.** Four historical RGB frames condition the
   LTX world model; nine future semantic-mask frames are the flow-matching
   target. The mask supervision exists only offline.
2. **Stage 2 — action post-training.** Initialize from the Stage-1 checkpoint,
   add the action expert, and jointly refine the backbone/action model. At
   inference the observations are RGB; no mask extractor is called.

PushT has one 224x224 camera, 2-D absolute actions, and 5-D state. A single
camera is a first-class `V=1` case; LIBERO's agent/wrist pair is `V=2`, not a
requirement of the architecture. The action
expert input is therefore 7-D (`action || state`). Converted episodes use the
same data contract consumed by the original MWM loader:

```text
mask_data/{train,val}/
  meta/info.json
  meta/tasks.jsonl
  meta/episodes.jsonl
  data/chunk-000/episode_000000.parquet
  statistics.json
  previews/episode_000000.png
```

Each parquet row contains `image`, `image_mask`, `actions`, `state`, and index
metadata. RGB/mask values are PNG bytes. By default `objects_of_interest` is
the cyan agent, yellow moving T block, and static green goal region. Use
`--no-include_goal` for an agent + moving-T-only ablation. Thresholding is tolerant to MP4 compression
and includes no learned/external segmenter. The choice is recorded in
`meta/mask_config.json`.

### View and mask-source alignment

The model contract is camera-count agnostic: every RGB key in `valid_cam` has
one same-view mask key in `valid_cam_mask`. The loader returns
`[B,C,V,T,H,W]`; PushT uses `V=1`, LIBERO uses `V=2`, and the transformer gets
the actual `n_view`. Its migrated implementation supports up to three view
embeddings. A 3-D robot benchmark still supplies 2-D camera projections here;
this MWM predicts image-plane semantic masks, not voxel/point-cloud masks.

Mask extraction is deliberately outside the trainer. Recommended precedence:

1. simulator instance/semantic IDs (LIBERO-style ground truth),
2. deterministic renderer colors or state-based rasterization (synthetic
   PushT),
3. offline Grounded-SAM/SAM2 for real RGB data without labels.

The existing nano-world-model PushT trace extractor uses the 5-D simulator
state to place agent/T-block points; it does not itself invoke SAM. A
Grounded-SAM2 checkout and checkpoints do exist under `/root/mu0` and
`pretrained_ckpts`, and can be used by a future real-image converter. The
training layout remains identical regardless of which offline extractor made
the masks.

## Convert and validate

All public workflow entry points live in `/root/nano-world-model/scripts/mask`.
Run the single-episode gate first:

```bash
cd /root/nano-world-model
/root/miniconda3/envs/mwm/bin/python scripts/mask/convert_pusht_single.py \
  --reset_output_split --overwrite
```

Then batch-convert a chosen number per split:

```bash
/root/miniconda3/envs/mwm/bin/python scripts/mask/convert_pusht_batch.py \
  --num_episodes 100 --reset --overwrite

/root/miniconda3/envs/mwm/bin/python scripts/mask/validate_data.py \
  /root/nano-world-model/data/converted_data/pusht_noise/mask_data/train
```

Omit `--num_episodes` to convert all episodes. `--start_episode` supports
subsets; use a fresh/reset output when changing the start because converted
episode indices are compacted from zero.

## Required checkpoints

- `GE_base_fast_v0.1.safetensors`: initializes the Stage-1 LTX dynamics
  backbone; it is not a mask-specific checkpoint.
- LTX-Video `tokenizer/`, `text_encoder/`, `vae/`, and `model_index.json`:
  text conditioning and RGB/mask latent encoding/decoding. The full upstream
  LTX denoiser is not needed because GE-Base supplies the transformer weights.
- Stage-1 output checkpoint: required to initialize Stage 2.

The LTX T5 encoder is about 19 GB, so the PushT configs encode the single fixed
task caption and unconditional caption once, then release T5 before loading the
VAE and GE backbone. This preserves the expected 4096-D text conditioning and
makes the workflow practical on the 24 GB 3090. VAE and GE remain resident;
the installed bitsandbytes 8-bit AdamW is enabled to reduce optimizer state.

Expected paths are under `/root/nano-world-model/pretrained_ckpts`. If the server
can reach Hugging Face, `scripts/download_checkpoints.sh` prepares them.

The required GE, T5 tokenizer/encoder and LTX VAE files have been downloaded
and verified on 30374. Launchers still fail fast if a required path is absent.

## Train, infer, and evaluate

```bash
# Stage 1
bash scripts/mask/train_stage1.sh

# Stage 2
bash scripts/mask/train_stage2.sh \
  /root/nano-world-model/data/results/mask_training/pusht/stage1/RUN/step_N/diffusion_pytorch_model.safetensors

# Open-loop validation (Stage 2 by default)
bash scripts/mask/inference.sh CHECKPOINT stage2

# Closed-loop PushT simulator evaluation
bash scripts/mask/eval_pusht.sh STAGE2_CHECKPOINT
```

Open-loop inference replays held-out recorded observations and compares the
predicted action sequence with dataset ground truth. It diagnoses model fit but
does not execute an action. Closed-loop evaluation executes each prediction in
the pymunk simulator, feeds the resulting observation back into the model, and
reports task success/goal coverage while saving rollout videos. Errors can
compound only in the latter.

All new run artifacts are rooted at
`/root/nano-world-model/data/results/mask_training`. Training creates a dated
run directory containing the resolved `config.json`, rank logs, TensorBoard
events, and `step_N/` checkpoints. Stage-1 validation writes GT/predicted mask
MP4s; Stage-2 inference writes action comparison plots; closed-loop evaluation
writes `eval_metrics.json` plus success/failure rollout MP4s.

The released MWM settings use TensorBoard, not W&B (`report_to: None`). They are
preserved: Stage 1 logs every 20 steps and saves/validates every 2000; Stage 2
logs every 20 and saves every 1000, with online validation effectively disabled
in favor of post-training open-loop inference. Start TensorBoard or export a
static curve with:

```bash
bash scripts/mask/tensorboard.sh
/root/miniconda3/envs/mwm/bin/python scripts/mask/visualize_loss.py \
  --log_file /path/to/log_rank0_TIMESTAMP.txt --smooth 100
```

For a one-step integration test, prefix either training command with
`TRAIN_STEPS=1`. Configs default to one GPU and batch size one for a 24 GB
RTX 3090; gradient checkpointing and bf16 are enabled.

Verified on 30374 with the two-episode converted smoke set: Stage 1 completed
one optimizer step at about 15.4 GB peak GPU memory, Stage 2 completed one
7-D action-expert step at about 16.6 GB, and Stage-2 open-loop inference wrote
an action plot. All three commands exited successfully.

The pre-existing `mwm` environment contained DeepSpeed 0.15.3 but no CUDA
toolkit/`CUDA_HOME`; Transformers imported that broken optional installation
even though DeepSpeed was disabled in YAML. It was removed because this
single-GPU workflow uses native Accelerate. PyTorch CUDA runtime training is
unaffected, and runner/model imports now pass.

## Provenance

The model/runner implementation is directly migrated from the supplied
`/root/mask-world-model` reference repository (MWM / Genie-Envisioner stack).
Check that repository's upstream Apache-2.0 vs. CC BY-NC-SA notices before
redistribution. New PushT conversion, configs, validation and launch scripts
are local to this migration.
