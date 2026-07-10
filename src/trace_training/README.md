# PushT mu0 Trace Pipeline

This directory contains the nano-local PushT 2D trace pipeline used for the mu0/SmolVLA trace experiments. It no longer depends on `/root/mu0/src` at runtime: the small vendored compatibility copy lives in `mu0_compat/lerobot`.

Current representation:

- 2D trace only, no depth.
- Manual dense PushT keypoints: `3` round-ball/agent points + `6` moving dark/grey T-block points = `9` points.
- The green goal T is not traced.
- Data format is a mu0 TraceDataset-compatible layout under `converted_data/.../mu0_trace_data`.

## Files kept here

- `extract_pusht.py` — PushT state/RGB to 2D keypoint trace conversion.
- `extract_mu0_layout.py` — raw PushT data -> mu0 TraceDataset-compatible episode layout.
- `viz.py` — selected-keypoint and trace overlay visualization helpers.
- `train_trace_mu0.py` — RGB-conditioned mu0/SmolVLA trace training.
- `predict_trace_mu0.py` — checkpoint eval/prediction with RGB overlay PNG/MP4 outputs.
- `mu0_compat/lerobot/` — vendored mu0/lerobot code needed by the local train/predict scripts.

Use the Python 3.12 env on ssh30374:

```bash
/root/miniconda3/envs/mu0/bin/python --version
```

## 1. Extract one episode into mu0 layout

```bash
cd /root/nano-world-model
/root/miniconda3/envs/mu0/bin/python src/trace_training/extract_mu0_layout.py \
  --input-root /root/nano-world-model/data/dino_wm_data/pusht_noise \
  --output-root /root/nano-world-model/data/converted_data/pusht_noise/mu0_trace_data \
  --split train \
  --episode-index 0 \
  --history-len 8 \
  --future-len 32 \
  --image-size 512 \
  --select-mode manual \
  --manual-density dense \
  --dense-agent-points 3 \
  --dense-block-points 6 \
  --save-visualization \
  --save-video \
  --overwrite
```

Outputs per episode:

```text
episode_000/
├── images.npy
├── curated_training_texts.json
├── metadata.json
├── samples/
│   ├── frame_indices.npy
│   ├── offsets.npy
│   ├── is_moving.npy
│   ├── traj.npy
│   ├── traj_history.npy
│   ├── valid_steps.npy
│   ├── valid_steps_history.npy
│   └── cluster_ids.npy
└── visualizations/
    ├── 01_selected_keypoints.png
    ├── 02_tracks_2d_final.png
    └── 02_tracks_2d.mp4
```

## 2. Batch extract the first 100 train episodes

This is the currently used 100-episode dataset.

```bash
cd /root/nano-world-model
/root/miniconda3/envs/mu0/bin/python src/trace_training/extract_mu0_layout.py \
  --input-root /root/nano-world-model/data/dino_wm_data/pusht_noise \
  --output-root /root/nano-world-model/data/converted_data/pusht_noise/mu0_trace_data \
  --split train \
  --max-episodes 100 \
  --history-len 8 \
  --future-len 32 \
  --image-size 512 \
  --select-mode manual \
  --manual-density dense \
  --dense-agent-points 3 \
  --dense-block-points 6 \
  --save-visualization \
  --no-save-video \
  --overwrite
```

Dataset path:

```text
/root/nano-world-model/data/converted_data/pusht_noise/mu0_trace_data/train/episode_000 ... episode_099
```

## 3. Train mu0 trace policy

The local SmolVLM2 model files are stored at:

```text
/root/nano-world-model/data/results/hf_models/SmolVLM2-256M-Video-Instruct
```

Run:

```bash
cd /root/nano-world-model
unset HF_ENDPOINT
export HF_HOME=/root/nano-world-model/data/results/hf_cache

CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/mu0/bin/python src/trace_training/train_trace_mu0.py \
  --data_root /root/nano-world-model/data/converted_data/pusht_noise/mu0_trace_data \
  --data_format mu0_layout \
  --job_name pusht_mu0_trace_100ep_3agent6block \
  --history_len 8 \
  --future_len 32 \
  --n_min 1 \
  --n_max 9 \
  --image_size 256 \
  --batch_size 2 \
  --num_workers 4 \
  --steps 50000 \
  --log_freq 50 \
  --save_freq 2000 \
  --eval_every_n_steps 2000 \
  --eval_max_batches 10 \
  --vis_num_samples 4 \
  --device cuda \
  --dtype bfloat16 \
  --gradient_checkpointing \
  --vlm_model_name /root/nano-world-model/data/results/hf_models/SmolVLM2-256M-Video-Instruct \
  --load_vlm_weights \
  --num_vlm_layers 20 \
  --num_expert_layers 20 \
  --expert_width_multiplier 0.5 \
  --freeze_vision_encoder \
  --train_expert_only \
  --lr 1e-4 \
  --no-use_dino \
  --no-trace_done_head \
  --wandb_enable \
  --wandb_mode online
```

Results are written under:

```text
/root/nano-world-model/data/results/trace_train_mu0/<timestamp>_<job_name>/
```

## 4. Predict/evaluate a checkpoint

Example using the completed run:

```bash
cd /root/nano-world-model
unset HF_ENDPOINT
export HF_HOME=/root/nano-world-model/data/results/hf_cache

CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/mu0/bin/python src/trace_training/predict_trace_mu0.py \
  --checkpoint /root/nano-world-model/data/results/trace_train_mu0/20260710_164013_pusht_mu0_trace_100ep_3agent6block/checkpoints/final.pt \
  --test_dirs '[/root/nano-world-model/data/converted_data/pusht_noise/mu0_trace_data/train/episode_*]' \
  --delta_stats_path /root/nano-world-model/data/results/trace_train_mu0/20260710_164013_pusht_mu0_trace_100ep_3agent6block/delta_stats.json \
  --first_frame_only true \
  --first_frame_offset '[4,8,12]' \
  --n_min 9 \
  --n_max 9 \
  --use_kp_from_dataset true \
  --use_depth_from none \
  --no_provide_history true \
  --num_samples_for_metrics 1 \
  --diagnose_alignment true \
  --output_dir /root/nano-world-model/data/results/trace_train_mu0/20260710_164013_pusht_mu0_trace_100ep_3agent6block/predict_final \
  --seed 0
```

Outputs:

```text
predict_final/
├── config.json
├── metrics.json
├── images/sample_*.png   # RGB overlay: GT orange, prediction red
└── videos/sample_*.mp4
```

Notes:

- `n_min/n_max` control how many keypoints are sampled per training/eval sample. For this PushT data, `n_min=9,n_max=9` means always use all 9 points.
- `--no_provide_history true` masks trace history at eval time, matching the mu0 image-only style sanity setting.
- This PushT checkpoint was trained without depth, so use `--use_depth_from none`.
