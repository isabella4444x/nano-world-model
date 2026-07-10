# Dino Feature Training in nano-world-model

This directory is the nano-local port of `/root/dino_wm` for DINO feature world-model training. It is self-contained under `src/dinofeat_training` and can be launched from the nano repo root.

## Data

Default PushT data path:

```bash
/root/nano-world-model/data/dino_wm_data/pusht_noise
```

Validate the layout:

```bash
cd /root/nano-world-model
/root/miniconda3/envs/dino_wm/bin/python src/dinofeat_training/convert_pusht_data.py \
  --input-root /root/nano-world-model/data/dino_wm_data/pusht_noise
```

If needed, materialize another raw PushT directory into the expected layout:

```bash
/root/miniconda3/envs/dino_wm/bin/python src/dinofeat_training/convert_pusht_data.py \
  --input-root /path/to/pusht_noise \
  --output-root /root/nano-world-model/data/dino_wm_data/pusht_noise \
  --mode symlink \
  --overwrite
```

## Train

Main command, matching the original dino_wm pipeline:

```bash
cd /root/nano-world-model
CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/dino_wm/bin/python src/dinofeat_training/train.py \
  --config-name train.yaml \
  env=pusht \
  frameskip=5 \
  num_hist=3
```

Useful smoke-test override:

```bash
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/dino_wm/bin/python src/dinofeat_training/train.py \
  --config-name train.yaml env=pusht frameskip=5 num_hist=3 \
  training.epochs=1 training.batch_size=2 env.dataset.n_rollout=2 env.num_workers=0 debug=true
```

Checkpoints and Hydra outputs default to:

```text
/root/nano-world-model/data/results/dinofeat_training/outputs/...
```

## Notes

- The copied training, model, and dataset code stays under this package so it does not collide with the main nano packages.
- Planning imports use nano `src/environments` instead of the dino_wm top-level `env` package.
- The default encoder is DINOv2 small patch tokens (`dinov2_vits14`, `x_norm_patchtokens`), with predictor and VQ-VAE decoder copied from dino_wm.
- DINOv2 code is loaded from `/root/nano-world-model/third_party/dinov2` when present. Pretrained weights are searched under `/root/nano-world-model/pretrained_ckpts` first; any torch.hub downloads are redirected to `/root/nano-world-model/pretrained_ckpts/torch_hub`.

## Decoder training

The default nano config trains the DINO feature predictor only (`has_decoder=false`) so the plain PushT command runs on the local RTX 3090. To also train the VQ-VAE image decoder, use explicit overrides such as `has_decoder=true model.train_decoder=true training.batch_size=1`, and expect much higher memory use.
