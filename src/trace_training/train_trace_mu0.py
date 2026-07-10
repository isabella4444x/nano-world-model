from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import random
import shutil
import signal
import sys
from pathlib import Path
from typing import Any

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
LOCAL_MU0_COMPAT = Path(__file__).resolve().parent / 'mu0_compat'
if str(LOCAL_MU0_COMPAT) not in sys.path:
    sys.path.insert(0, str(LOCAL_MU0_COMPAT))

if sys.version_info < (3, 12):
    raise RuntimeError(
        "train_trace_mu0.py needs Python >=3.12 because the vendored mu0 SmolVLA code uses Python 3.12 syntax. "
        "Use the /root/miniconda3/envs/mu0 environment on ssh30374."
    )

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from lerobot.datasets.trace_dataset import (
    CURRENT_KP_KEY,
    IMAGE_KEY,
    KEY_PAD_MASK_KEY,
    TASK_KEY,
    TRAJ_FUTURE_KEY,
    TRAJ_HISTORY_KEY,
    VALID_FUTURE_KEY,
    trace_collate_fn,
    TraceDataset,
)
from lerobot.policies.mu0.configuration_smolvla import SmolVLAConfig
from lerobot.policies.mu0.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


def signal_handler(sig, frame):
    print('\nInterrupt received. Force quitting.')
    import os
    os._exit(0)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser('mu0-style RGB-conditioned trace training for PushT converted traces')
    p.add_argument('--data_root', default='/root/nano-world-model/data/converted_data/pusht_noise/mu0_trace_data')
    p.add_argument('--data_format', default='mu0_layout', choices=['mu0_layout'])
    p.add_argument('--output_dir', default=None)
    p.add_argument('--job_name', default='pusht_mu0_trace')
    p.add_argument('--instruction', default='push T to the goal pose')
    p.add_argument('--history_len', type=int, default=8)
    p.add_argument('--future_len', type=int, default=32)
    p.add_argument('--n_min', type=int, default=1)
    p.add_argument('--n_max', type=int, default=32)
    p.add_argument('--image_size', type=int, default=512)
    p.add_argument('--source_image_size', type=int, default=512)
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--batch_size', type=int, default=2)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--steps', type=int, default=200000)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--vlm_lr_multiplier', type=float, default=1.0)
    p.add_argument('--weight_decay', type=float, default=1e-10)
    p.add_argument('--grad_clip_norm', type=float, default=10.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--dtype', default='bfloat16', choices=['float32', 'bfloat16', 'float16'])
    p.add_argument('--use_delta_target', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--delta_scale_x', type=float, default=1.0)
    p.add_argument('--delta_scale_y', type=float, default=1.0)
    p.add_argument('--delta_scale_z', type=float, default=1.0)
    p.add_argument('--trace_bspline_n_ctrl', type=int, default=10)
    p.add_argument('--trace_bspline_ctrl_per_token', type=int, default=10)
    p.add_argument('--trace_bspline_reg_lambda', type=float, default=0.2)
    p.add_argument('--trace_bspline_reg_order', type=int, default=1)
    p.add_argument('--trace_bspline_ctrl_clip', type=float, default=1.5)
    p.add_argument('--trace_group_horizon', type=int, default=8)
    p.add_argument('--trace_history_full_mask_prob', type=float, default=0.5)
    p.add_argument('--trace_history_kp_dropout_prob', type=float, default=0.3)
    p.add_argument('--rgb_jitter_strength', type=float, default=0.3)
    p.add_argument('--trace_done_head', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--done_loss_weight', type=float, default=0.5)
    p.add_argument('--done_bias_init', type=float, default=3.0)
    p.add_argument('--done_threshold', type=float, default=0.5)
    p.add_argument('--rigidity_regularization_weight', type=float, default=0.0)
    p.add_argument('--use_dino', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--dino_model_name', default='facebook/dinov2-base')
    p.add_argument('--dino_input_size', type=int, default=518)
    p.add_argument('--vlm_model_name', default='HuggingFaceTB/SmolVLM2-500M-Video-Instruct')
    p.add_argument('--load_vlm_weights', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--pretrained_path', default=None)
    p.add_argument('--freeze_vision_encoder', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--train_expert_only', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--num_vlm_layers', type=int, default=16)
    p.add_argument('--num_expert_layers', type=int, default=-1)
    p.add_argument('--expert_width_multiplier', type=float, default=0.75)
    p.add_argument('--num_inference_steps', type=int, default=4)
    p.add_argument('--tokenizer_max_length', type=int, default=48)
    p.add_argument('--gradient_checkpointing', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--log_freq', type=int, default=50)
    p.add_argument('--save_freq', type=int, default=3000)
    p.add_argument('--eval_every_n_steps', type=int, default=3000)
    p.add_argument('--eval_max_batches', type=int, default=20)
    p.add_argument('--vis_num_samples', type=int, default=5)
    p.add_argument('--max_train_samples', type=int, default=0)
    p.add_argument('--max_val_samples', type=int, default=0)
    p.add_argument('--wandb_enable', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--wandb_project', default='nanowm_trace')
    p.add_argument('--wandb_mode', default='offline')
    p.add_argument('--resume_from', default=None, help='checkpoint .pt from this script')
    return p.parse_args()


def make_output_dir(args) -> Path:
    if args.output_dir:
        out = Path(args.output_dir)
    else:
        now = dt.datetime.now()
        out = Path('/root/nano-world-model/data/results/trace_train_mu0') / f'{now:%Y%m%d_%H%M%S}_{args.job_name}'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'checkpoints').mkdir(exist_ok=True)
    (out / 'eval_videos').mkdir(exist_ok=True)
    (out / 'eval_images').mkdir(exist_ok=True)
    return out


def setup_logging(out: Path):
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.StreamHandler(), logging.FileHandler(out / 'train.log')],
        force=True,
    )


def build_policy(args, delta_scale, device):
    cfg = SmolVLAConfig(
        trace_mode=True,
        vlm_model_name=args.vlm_model_name,
        history_len=args.history_len,
        future_len=args.future_len,
        n_min=args.n_min,
        n_max=args.n_max,
        num_steps=args.num_inference_steps,
        freeze_vision_encoder=args.freeze_vision_encoder,
        train_expert_only=args.train_expert_only,
        load_vlm_weights=args.load_vlm_weights,
        vlm_lr_multiplier=args.vlm_lr_multiplier,
        num_vlm_layers=args.num_vlm_layers,
        num_expert_layers=args.num_expert_layers,
        expert_width_multiplier=args.expert_width_multiplier,
        resize_imgs_with_padding=(args.image_size, args.image_size),
        tokenizer_max_length=args.tokenizer_max_length,
        trace_group_horizon=args.trace_group_horizon,
        trace_history_full_mask_prob=args.trace_history_full_mask_prob,
        trace_history_kp_dropout_prob=args.trace_history_kp_dropout_prob,
        optimizer_lr=args.lr,
        device=str(device),
        use_depth=False,
        use_dino=args.use_dino,
        dino_model_name=args.dino_model_name,
        dino_input_size=args.dino_input_size,
        rigidity_loss_weight=args.rigidity_regularization_weight,
        trace_done_head=args.trace_done_head,
        done_loss_weight=args.done_loss_weight,
        done_bias_init=args.done_bias_init,
        done_threshold=args.done_threshold,
        trace_bspline_n_ctrl=args.trace_bspline_n_ctrl,
        trace_bspline_ctrl_per_token=args.trace_bspline_ctrl_per_token,
        delta_scale=tuple(delta_scale) if delta_scale is not None else None,
    )
    cfg.validate_features()
    if args.pretrained_path:
        policy = SmolVLAPolicy.from_pretrained(args.pretrained_path, config=cfg, strict=False)
    else:
        policy = SmolVLAPolicy(cfg)
    if args.gradient_checkpointing and hasattr(policy.model, 'gradient_checkpointing_enable'):
        policy.model.gradient_checkpointing_enable()
    return policy.to(device)


def make_tokenizer(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.vlm_model_name)
    tok.padding_side = 'right'
    return tok


def move_and_tokenize(batch: dict[str, Any], tokenizer, args, device):
    prompts = [f"Task: {(t.strip() or args.instruction)}\n" for t in batch[TASK_KEY]]
    enc = tokenizer(prompts, padding='max_length', max_length=args.tokenizer_max_length, truncation=True, return_tensors='pt')
    out = {k: v for k, v in batch.items() if k != TASK_KEY}
    out[OBS_LANGUAGE_TOKENS] = enc['input_ids']
    out[OBS_LANGUAGE_ATTENTION_MASK] = enc['attention_mask'].bool()
    for k, v in out.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
    return out


def _episode_dirs(root: str, split: str) -> list[str]:
    split_dir = Path(root).expanduser().resolve() / split
    dirs = sorted(str(p) for p in split_dir.glob("episode_*") if p.is_dir())
    if not dirs:
        raise FileNotFoundError(f"No episode_* dirs found under {split_dir}")
    return dirs


def make_loaders(args, delta_scale):
    g = torch.Generator().manual_seed(args.seed)
    train_dirs = _episode_dirs(args.data_root, 'train')
    val_dirs = _episode_dirs(args.data_root, 'val') if (Path(args.data_root) / 'val').exists() else train_dirs[:1]
    train_ds = TraceDataset(
        train_dirs,
        future_len=args.future_len,
        history_len=args.history_len,
        n_min=args.n_min,
        n_max=args.n_max,
        image_size=args.image_size,
        seed=args.seed,
        min_future_motion=0.0,
        delta_scale=delta_scale,
        load_depth=False,
        rgb_jitter_strength=args.rgb_jitter_strength,
        bspline_n_ctrl=args.trace_bspline_n_ctrl,
        bspline_reg_lambda=args.trace_bspline_reg_lambda,
        bspline_reg_order=args.trace_bspline_reg_order,
        bspline_ctrl_clip=args.trace_bspline_ctrl_clip,
        load_cluster_ids=args.rigidity_regularization_weight > 0.0,
    )
    val_ds = TraceDataset(
        val_dirs,
        future_len=args.future_len,
        history_len=args.history_len,
        n_min=args.n_min,
        n_max=args.n_max,
        image_size=args.image_size,
        seed=args.seed + 1,
        min_future_motion=0.0,
        delta_scale=delta_scale,
        load_depth=False,
        rgb_jitter_strength=0.0,
        bspline_n_ctrl=args.trace_bspline_n_ctrl,
        bspline_reg_lambda=args.trace_bspline_reg_lambda,
        bspline_reg_order=args.trace_bspline_reg_order,
        bspline_ctrl_clip=args.trace_bspline_ctrl_clip,
        load_cluster_ids=args.rigidity_regularization_weight > 0.0,
    )
    if args.max_train_samples:
        from torch.utils.data import Subset
        train_ds = Subset(train_ds, list(range(min(len(train_ds), int(args.max_train_samples)))))
    if args.max_val_samples:
        from torch.utils.data import Subset
        val_ds = Subset(val_ds, list(range(min(len(val_ds), int(args.max_val_samples)))))
    collate = trace_collate_fn
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True, collate_fn=collate, persistent_workers=args.num_workers > 0, generator=g)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, drop_last=False, collate_fn=collate, persistent_workers=args.num_workers > 0)
    return train_ds, val_ds, train_loader, val_loader


def save_checkpoint(out: Path, step: int, policy, opt, args, metrics: dict[str, float] | None, name: str):
    ckpt_dir = out / 'checkpoints'
    payload = {
        'step': step,
        'model': policy.state_dict(),
        'optimizer': opt.state_dict(),
        'args': vars(args),
        'metrics': metrics or {},
    }
    path = ckpt_dir / name
    torch.save(payload, path)
    latest = ckpt_dir / 'latest.pt'
    if path.name != 'latest.pt':
        shutil.copyfile(path, latest)
    logging.info(f'saved checkpoint: {path}')
    return path


def unscale_future(batch, pred, delta_scale):
    current = batch[CURRENT_KP_KEY][:, :, None, :]
    if delta_scale is not None:
        scale = torch.tensor(delta_scale, device=pred.device, dtype=pred.dtype).view(1, 1, 1, 3)
        pred_abs = pred * scale + current
        gt_abs = batch[TRAJ_FUTURE_KEY] * scale + current
    else:
        pred_abs = pred
        gt_abs = batch[TRAJ_FUTURE_KEY]
    return pred_abs, gt_abs


def render_eval_video(batch, pred_abs, gt_abs, out_mp4: Path, source_image_size: int = 512, fps: float = 12.0):
    # Uses normalized xy [-1,1] and current image as background for a compact prediction video.
    import cv2
    img = batch[IMAGE_KEY][0].detach().cpu().clamp(0, 1)
    rgb = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    h, w = rgb.shape[:2]
    pred = pred_abs[0, :, :, :2].detach().cpu().numpy()
    gt = gt_abs[0, :, :, :2].detach().cpu().numpy()
    cur = batch[CURRENT_KP_KEY][0, :, :2].detach().cpu().numpy()
    kpm = batch[KEY_PAD_MASK_KEY][0].detach().cpu().numpy().astype(bool)
    def to_px(x):
        y = (x + 1.0) * 0.5
        y[..., 0] *= w
        y[..., 1] *= h
        return y
    pred_px, gt_px, cur_px = to_px(pred), to_px(gt), to_px(cur)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for t in range(pred_px.shape[1]):
        canvas = rgb.copy()
        for p in np.flatnonzero(kpm):
            gt_line = np.concatenate([cur_px[p:p+1], gt_px[p, :t+1]], axis=0).astype(np.int32)
            pr_line = np.concatenate([cur_px[p:p+1], pred_px[p, :t+1]], axis=0).astype(np.int32)
            cv2.polylines(canvas, [gt_line], False, (255, 127, 14), 2, lineType=cv2.LINE_AA)
            for i in range(len(pr_line) - 1):
                if i % 2 == 0:
                    cv2.line(canvas, tuple(pr_line[i]), tuple(pr_line[i+1]), (220, 40, 40), 2, lineType=cv2.LINE_AA)
        cv2.putText(canvas, 'GT solid / Pred dashed', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 3, cv2.LINE_AA)
        cv2.putText(canvas, 'GT solid / Pred dashed', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20,20,20), 1, cv2.LINE_AA)
        writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    writer.release()


@torch.no_grad()
def evaluate(policy, loader, tokenizer, args, device, out: Path, step: int, writer=None, wandb_run=None):
    policy.eval()
    losses = []
    first_batch = None
    first_pred_abs = None
    first_gt_abs = None
    delta_scale = (args.delta_scale_x, args.delta_scale_y, args.delta_scale_z) if args.use_delta_target else None
    for i, raw in enumerate(loader):
        batch = move_and_tokenize(raw, tokenizer, args, device)
        loss, loss_dict = policy(batch)
        losses.append(float(loss.detach().cpu()))
        if first_batch is None:
            pred = policy.predict_trace(batch, num_steps=policy.config.num_steps)
            if isinstance(pred, dict):
                pred = pred['traces']
            pred_abs, gt_abs = unscale_future(batch, pred, delta_scale)
            first_batch = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in batch.items()}
            first_pred_abs = pred_abs.detach().cpu()
            first_gt_abs = gt_abs.detach().cpu()
        if args.eval_max_batches and i + 1 >= args.eval_max_batches:
            break
    metrics = {'eval/loss': float(np.mean(losses)) if losses else math.inf}
    if writer:
        writer.add_scalar('eval/loss', metrics['eval/loss'], step)
    if wandb_run:
        wandb_run.log(metrics, step=step)
    if first_batch is not None and first_pred_abs is not None:
        video_path = out / 'eval_videos' / f'step_{step:08d}.mp4'
        render_eval_video(first_batch, first_pred_abs, first_gt_abs, video_path, args.source_image_size)
        logging.info(f'eval video: {video_path}')
        if wandb_run:
            import wandb
            wandb_run.log({'eval/video': wandb.Video(str(video_path), fps=12, format='mp4')}, step=step)
    return metrics


def main():
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    args = parse_args()
    seed_all(args.seed)
    out = make_output_dir(args)
    setup_logging(out)
    (out / 'config.json').write_text(json.dumps(vars(args), indent=2))
    device = torch.device('cuda' if args.device == 'cuda' and torch.cuda.is_available() else 'cpu')
    delta_scale = (args.delta_scale_x, args.delta_scale_y, args.delta_scale_z) if args.use_delta_target else None
    (out / 'delta_stats.json').write_text(json.dumps({
        'target_kind': 'anchor_delta' if delta_scale is not None else 'absolute',
        'delta_scale_x': args.delta_scale_x,
        'delta_scale_y': args.delta_scale_y,
        'delta_scale_z': args.delta_scale_z,
    }, indent=2))
    logging.info(json.dumps(vars(args), indent=2))
    logging.info(f'device={device} delta_scale={delta_scale}')

    train_ds, val_ds, train_loader, val_loader = make_loaders(args, delta_scale)
    logging.info(f"data train={len(train_ds)} val={len(val_ds)} P={getattr(train_ds, 'num_points', 'dynamic')}")
    tokenizer = make_tokenizer(args)
    policy = build_policy(args, delta_scale, device)
    opt = torch.optim.AdamW(policy.get_optim_params(), lr=args.lr, weight_decay=args.weight_decay)
    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location='cpu')
        policy.load_state_dict(ckpt['model'], strict=True)
        opt.load_state_dict(ckpt['optimizer'])
        start_step = int(ckpt.get('step', 0))
    else:
        start_step = 0
    logging.info(f'model params={sum(p.numel() for p in policy.parameters()):,} trainable={sum(p.numel() for p in policy.parameters() if p.requires_grad):,}')

    writer = SummaryWriter(out / 'tb')
    wandb_run = None
    if args.wandb_enable:
        import wandb
        wandb_run = wandb.init(project=args.wandb_project, name=args.job_name, dir=str(out), mode=args.wandb_mode, config=vars(args))

    dtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[args.dtype]
    use_amp = device.type == 'cuda' and dtype != torch.float32
    step = start_step
    best_loss = math.inf
    pbar = tqdm(total=args.steps, initial=step, desc='train_trace_mu0')
    while step < args.steps:
        for raw in train_loader:
            policy.train()
            batch = move_and_tokenize(raw, tokenizer, args, device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=dtype):
                loss, loss_dict = policy(batch)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip_norm)
            opt.step()
            step += 1
            pbar.update(1)
            if step % args.log_freq == 0:
                payload = {'train/loss': float(loss.detach().cpu()), 'train/grad_norm': float(grad_norm.detach().cpu())}
                for k, v in loss_dict.items():
                    if isinstance(v, (int, float)):
                        payload[f'train/{k}'] = float(v)
                logging.info(json.dumps({'step': step, **payload}))
                for k, v in payload.items():
                    writer.add_scalar(k, v, step)
                if wandb_run:
                    wandb_run.log(payload, step=step)
            metrics = None
            if args.eval_every_n_steps and step % args.eval_every_n_steps == 0:
                metrics = evaluate(policy, val_loader, tokenizer, args, device, out, step, writer, wandb_run)
                logging.info(json.dumps({'step': step, **metrics}))
                if metrics['eval/loss'] < best_loss:
                    best_loss = metrics['eval/loss']
                    save_checkpoint(out, step, policy, opt, args, metrics, 'best.pt')
            if args.save_freq and step % args.save_freq == 0:
                save_checkpoint(out, step, policy, opt, args, metrics, f'step_{step:08d}.pt')
            if step >= args.steps:
                break
    save_checkpoint(out, step, policy, opt, args, {'best_eval_loss': best_loss}, 'final.pt')
    writer.close()
    if wandb_run:
        wandb_run.finish()
    pbar.close()
    logging.info(f'[Done] {out}')


if __name__ == '__main__':
    main()
