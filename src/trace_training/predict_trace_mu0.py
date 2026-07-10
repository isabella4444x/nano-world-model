#!/usr/bin/env python
from __future__ import annotations

import argparse
import ast
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
LOCAL_MU0_COMPAT = Path(__file__).resolve().parent / 'mu0_compat'
if str(LOCAL_MU0_COMPAT) not in sys.path:
    sys.path.insert(0, str(LOCAL_MU0_COMPAT))

if sys.version_info < (3, 12):
    raise RuntimeError(
        "predict_trace_mu0.py needs Python >=3.12 because the vendored mu0 SmolVLA code uses Python 3.12 syntax. "
        "Use the /root/miniconda3/envs/mu0 environment on ssh30374."
    )

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from lerobot.datasets.trace_dataset import (
    CURRENT_KP_KEY,
    IMAGE_KEY,
    KEY_PAD_MASK_KEY,
    TASK_KEY,
    TRAJ_FUTURE_KEY,
    TRAJ_HISTORY_KEY,
    VALID_FUTURE_KEY,
    VALID_HISTORY_KEY,
    TraceDataset,
    trace_collate_fn,
)

from trace_training.train_trace_mu0 import build_policy, make_tokenizer, move_and_tokenize, unscale_future


def str2bool(v: str | bool) -> bool:
    if isinstance(v, bool):
        return v
    v = v.strip().lower()
    if v in {'1', 'true', 'yes', 'y', 'on'}:
        return True
    if v in {'0', 'false', 'no', 'n', 'off'}:
        return False
    raise argparse.ArgumentTypeError(f'expected bool, got {v!r}')


def parse_list_arg(raw: str | None) -> list[str]:
    if not raw:
        return []
    raw = raw.strip()
    if raw.startswith('[') and raw.endswith(']'):
        inner = raw[1:-1].strip()
        if not inner:
            return []
        try:
            value = ast.literal_eval(raw)
            if isinstance(value, (list, tuple)):
                return [str(x) for x in value]
        except Exception:
            pass
        return [x.strip().strip('"\'') for x in inner.split(',') if x.strip()]
    return [raw]


def parse_int_list(raw: str | int | None) -> list[int]:
    if raw is None:
        return [0]
    if isinstance(raw, int):
        return [raw]
    raw = raw.strip()
    if raw.startswith('[') and raw.endswith(']'):
        inner = raw[1:-1].strip()
        if not inner:
            return [0]
        return [int(x.strip()) for x in inner.split(',') if x.strip()]
    return [int(raw)]


def expand_dirs(patterns: list[str]) -> list[str]:
    out: list[str] = []
    for pat in patterns:
        matches = sorted(Path().glob(pat) if not pat.startswith('/') else Path('/').glob(pat[1:]))
        if matches:
            out.extend(str(p) for p in matches if p.is_dir())
        else:
            p = Path(pat).expanduser()
            if p.is_dir():
                out.append(str(p.resolve()))
    # Deduplicate while preserving order.
    seen = set()
    dedup = []
    for p in out:
        if p not in seen:
            seen.add(p)
            dedup.append(p)
    if not dedup:
        raise FileNotFoundError(f'No episode dirs matched: {patterns}')
    return dedup


def make_output_dir(path: str | None, checkpoint: Path) -> Path:
    if path:
        out = Path(path)
    else:
        out = checkpoint.resolve().parents[1] / 'predict_trace_mu0'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'images').mkdir(exist_ok=True)
    (out / 'videos').mkdir(exist_ok=True)
    return out


def load_delta_scale(path: str | None, ckpt_args: dict[str, Any]) -> tuple[float, float, float] | None:
    use_delta = bool(ckpt_args.get('use_delta_target', True))
    if not use_delta:
        return None
    if path:
        stats = json.loads(Path(path).read_text())
        return (float(stats.get('delta_scale_x', 1.0)), float(stats.get('delta_scale_y', 1.0)), float(stats.get('delta_scale_z', 1.0)))
    return (float(ckpt_args.get('delta_scale_x', 1.0)), float(ckpt_args.get('delta_scale_y', 1.0)), float(ckpt_args.get('delta_scale_z', 1.0)))


def first_frame_subset(dataset: TraceDataset, offsets: list[int]) -> Subset:
    by_video: dict[int, list[tuple[int, int]]] = {}
    for ds_idx, (video_idx, slot_idx) in enumerate(dataset._index):
        by_video.setdefault(int(video_idx), []).append((int(slot_idx), int(ds_idx)))
    selected: list[int] = []
    for video_idx in sorted(by_video):
        slots = sorted(by_video[video_idx])
        for off in offsets:
            if 0 <= off < len(slots):
                selected.append(slots[off][1])
    selected = sorted(set(selected))
    if not selected:
        raise RuntimeError(f'first_frame_only selected no samples for offsets={offsets}')
    return Subset(dataset, selected)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_px(x: np.ndarray, width: int, height: int) -> np.ndarray:
    y = (x[..., :2] + 1.0) * 0.5
    y[..., 0] *= width
    y[..., 1] *= height
    return y


def draw_prediction_still(rgb: np.ndarray, current: np.ndarray, pred: np.ndarray, gt: np.ndarray, valid_kp: np.ndarray, valid_future: np.ndarray, out_png: Path):
    canvas = rgb.copy()
    h, w = canvas.shape[:2]
    cur_px = to_px(current, w, h)
    pred_px = to_px(pred, w, h)
    gt_px = to_px(gt, w, h)
    for p in np.flatnonzero(valid_kp):
        valid_t = valid_future[p].astype(bool)
        if not valid_t.any():
            continue
        gt_line = np.concatenate([cur_px[p:p+1], gt_px[p, valid_t]], axis=0).astype(np.int32)
        pr_line = np.concatenate([cur_px[p:p+1], pred_px[p, valid_t]], axis=0).astype(np.int32)
        cv2.polylines(canvas, [gt_line], False, (30, 180, 255), 2, lineType=cv2.LINE_AA)  # RGB orange-ish
        cv2.polylines(canvas, [pr_line], False, (255, 60, 60), 2, lineType=cv2.LINE_AA)   # RGB red
        cv2.circle(canvas, tuple(cur_px[p].astype(np.int32)), 3, (80, 255, 80), -1, lineType=cv2.LINE_AA)
    cv2.putText(canvas, 'GT orange / Pred red / Current green', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255,255,255), 3, cv2.LINE_AA)
    cv2.putText(canvas, 'GT orange / Pred red / Current green', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20,20,20), 1, cv2.LINE_AA)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def draw_prediction_video(rgb: np.ndarray, current: np.ndarray, pred: np.ndarray, gt: np.ndarray, valid_kp: np.ndarray, valid_future: np.ndarray, out_mp4: Path, fps: float = 12.0):
    h, w = rgb.shape[:2]
    cur_px = to_px(current, w, h)
    pred_px = to_px(pred, w, h)
    gt_px = to_px(gt, w, h)
    T = pred.shape[1]
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for t in range(T):
        canvas = rgb.copy()
        for p in np.flatnonzero(valid_kp):
            valid_t = valid_future[p, : t + 1].astype(bool)
            if not valid_t.any():
                continue
            gt_line = np.concatenate([cur_px[p:p+1], gt_px[p, : t + 1][valid_t]], axis=0).astype(np.int32)
            pr_line = np.concatenate([cur_px[p:p+1], pred_px[p, : t + 1][valid_t]], axis=0).astype(np.int32)
            cv2.polylines(canvas, [gt_line], False, (30, 180, 255), 2, lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [pr_line], False, (255, 60, 60), 2, lineType=cv2.LINE_AA)
            cv2.circle(canvas, tuple(cur_px[p].astype(np.int32)), 3, (80, 255, 80), -1, lineType=cv2.LINE_AA)
        cv2.putText(canvas, f't={t+1}/{T}  GT orange / Pred red', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255,255,255), 3, cv2.LINE_AA)
        cv2.putText(canvas, f't={t+1}/{T}  GT orange / Pred red', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20,20,20), 1, cv2.LINE_AA)
        writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    writer.release()


def compute_metrics(pred: torch.Tensor, gt: torch.Tensor, valid_future: torch.Tensor, valid_kp: torch.Tensor) -> dict[str, float]:
    mask = valid_future.bool() & valid_kp[:, :, None].bool()
    if not mask.any():
        return {'l1': math.nan, 'ade': math.nan, 'fde': math.nan}
    diff = (pred[..., :2] - gt[..., :2]).abs()
    l1 = diff[mask].mean().item()
    dist = torch.linalg.norm(pred[..., :2] - gt[..., :2], dim=-1)
    ade = dist[mask].mean().item()
    fdes = []
    B, P, T = dist.shape
    for b in range(B):
        for p in range(P):
            m = mask[b, p]
            if m.any():
                last = torch.where(m)[0][-1]
                fdes.append(dist[b, p, last])
    fde = torch.stack(fdes).mean().item() if fdes else math.nan
    return {'l1': float(l1), 'ade': float(ade), 'fde': float(fde)}


def compute_min_metrics(pred_samples: torch.Tensor, gt: torch.Tensor, valid_future: torch.Tensor, valid_kp: torch.Tensor) -> dict[str, float]:
    """Compute best-of-N ADE/FDE over stochastic prediction samples.

    pred_samples: [S, B, P, T, 3]
    gt: [B, P, T, 3]
    """
    S, B, P, T, _ = pred_samples.shape
    mask = valid_future.bool() & valid_kp[:, :, None].bool()
    if not mask.any():
        return {'min_ade': math.nan, 'min_fde': math.nan}
    dist = torch.linalg.norm(pred_samples[..., :2] - gt[None, ..., :2], dim=-1)  # [S,B,P,T]
    ade_values = []
    fde_values = []
    for b in range(B):
        for p in range(P):
            m = mask[b, p]
            if not m.any():
                continue
            per_sample_ade = dist[:, b, p, m].mean(dim=-1)
            last = torch.where(m)[0][-1]
            per_sample_fde = dist[:, b, p, last]
            ade_values.append(per_sample_ade.min())
            fde_values.append(per_sample_fde.min())
    return {
        'min_ade': float(torch.stack(ade_values).mean().item()) if ade_values else math.nan,
        'min_fde': float(torch.stack(fde_values).mean().item()) if fde_values else math.nan,
    }


def parse_args():
    p = argparse.ArgumentParser('Evaluate a nano-local mu0 trace checkpoint on mu0-layout PushT traces.')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--test_dirs', required=True, help="Episode dirs or glob list, e.g. '[/root/.../train/episode_*]'")
    p.add_argument('--delta_stats_path', default=None)
    p.add_argument('--output_dir', default=None)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--num_inference_steps', type=int, default=None)
    p.add_argument('--device', default='cuda')
    p.add_argument('--dtype', default='bfloat16', choices=['float32', 'bfloat16', 'float16'])
    p.add_argument('--n_min', type=int, default=None)
    p.add_argument('--n_max', type=int, default=None)
    p.add_argument('--history_len', type=int, default=None)
    p.add_argument('--future_len', type=int, default=None)
    p.add_argument('--image_size', type=int, default=None)
    p.add_argument('--first_frame_only', type=str2bool, default=False)
    p.add_argument('--first_frame_offset', default='0')
    p.add_argument('--use_kp_from_dataset', type=str2bool, default=True)
    p.add_argument('--use_depth_from', default='none', choices=['none', 'data', 'pred'])
    p.add_argument('--no_provide_history', type=str2bool, default=True)
    p.add_argument('--num_samples_for_metrics', type=int, default=1)
    p.add_argument('--diagnose_alignment', type=str2bool, default=False)
    p.add_argument('--max_samples', type=int, default=0)
    p.add_argument('--save_videos', type=str2bool, default=True)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    if not args.use_kp_from_dataset:
        raise ValueError('This nano PushT evaluator currently expects --use_kp_from_dataset=true.')
    if args.use_depth_from != 'none':
        raise ValueError('This PushT checkpoint was trained without depth; use --use_depth_from=none.')
    seed_all(args.seed)
    checkpoint = Path(args.checkpoint)
    ckpt = torch.load(checkpoint, map_location='cpu')
    ckpt_args = dict(ckpt.get('args', {}))
    delta_scale = load_delta_scale(args.delta_stats_path, ckpt_args)

    model_args = dict(ckpt_args)
    model_args['load_vlm_weights'] = False
    model_args['pretrained_path'] = None
    model_args['device'] = args.device
    model_args['dtype'] = args.dtype
    if args.num_inference_steps is not None:
        model_args['num_inference_steps'] = args.num_inference_steps
    ns = SimpleNamespace(**model_args)

    device = torch.device('cuda' if args.device == 'cuda' and torch.cuda.is_available() else 'cpu')
    policy = build_policy(ns, delta_scale, device)
    missing, unexpected = policy.load_state_dict(ckpt['model'], strict=False)
    if missing or unexpected:
        print(f'[WARN] load_state_dict missing={len(missing)} unexpected={len(unexpected)}')
        if missing:
            print('  missing[:10]=', missing[:10])
        if unexpected:
            print('  unexpected[:10]=', unexpected[:10])
    policy.eval()
    tokenizer = make_tokenizer(ns)

    test_dirs = expand_dirs(parse_list_arg(args.test_dirs))
    history_len = args.history_len or int(ckpt_args.get('history_len', 8))
    future_len = args.future_len or int(ckpt_args.get('future_len', 32))
    image_size = args.image_size or int(ckpt_args.get('image_size', 256))
    n_min = args.n_min or int(ckpt_args.get('n_min', 1))
    n_max = args.n_max or int(ckpt_args.get('n_max', n_min))
    dataset = TraceDataset(
        test_dirs,
        future_len=future_len,
        history_len=history_len,
        n_min=n_min,
        n_max=n_max,
        image_size=image_size,
        seed=args.seed,
        min_future_motion=0.0,
        delta_scale=delta_scale,
        load_depth=False,
        rgb_jitter_strength=0.0,
        bspline_n_ctrl=int(ckpt_args.get('trace_bspline_n_ctrl', 10)),
        bspline_reg_lambda=float(ckpt_args.get('trace_bspline_reg_lambda', 0.2)),
        bspline_reg_order=int(ckpt_args.get('trace_bspline_reg_order', 1)),
        bspline_ctrl_clip=float(ckpt_args.get('trace_bspline_ctrl_clip', 1.5)),
        load_cluster_ids=False,
    )
    if args.first_frame_only:
        dataset = first_frame_subset(dataset, parse_int_list(args.first_frame_offset))
    if args.max_samples:
        dataset = Subset(dataset, list(range(min(len(dataset), args.max_samples))))

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=trace_collate_fn)
    out = make_output_dir(args.output_dir, checkpoint)
    (out / 'config.json').write_text(json.dumps(vars(args), indent=2))
    print(f'[Eval] checkpoint={checkpoint}')
    print(f'[Eval] dirs={len(test_dirs)} samples={len(dataset)} output={out}')

    dtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[args.dtype]
    use_amp = device.type == 'cuda' and dtype != torch.float32
    all_metrics: list[dict[str, float]] = []
    sample_id = 0
    with torch.no_grad():
        for raw in tqdm(loader, desc='predict_trace_mu0'):
            if args.no_provide_history:
                raw[TRAJ_HISTORY_KEY] = torch.zeros_like(raw[TRAJ_HISTORY_KEY])
                raw[VALID_HISTORY_KEY] = torch.zeros_like(raw[VALID_HISTORY_KEY]).bool()
            batch = move_and_tokenize(raw, tokenizer, ns, device)
            pred_abs_samples = []
            gt_abs = None
            for sample_idx in range(args.num_samples_for_metrics):
                with torch.cuda.amp.autocast(enabled=use_amp, dtype=dtype):
                    pred = policy.predict_trace(batch, num_steps=policy.config.num_steps)
                if isinstance(pred, dict):
                    pred = pred['traces']
                pred_abs_i, gt_abs_i = unscale_future(batch, pred, delta_scale)
                pred_abs_samples.append(pred_abs_i.detach().cpu())
                if gt_abs is None:
                    gt_abs = gt_abs_i.detach().cpu()
            pred_abs_stack = torch.stack(pred_abs_samples, dim=0)
            pred_abs = pred_abs_stack[0]
            valid_future_cpu = batch[VALID_FUTURE_KEY].detach().cpu()
            valid_kp_cpu = batch[KEY_PAD_MASK_KEY].detach().cpu()
            metrics = compute_metrics(pred_abs, gt_abs, valid_future_cpu, valid_kp_cpu)
            if args.num_samples_for_metrics > 1:
                metrics.update(compute_min_metrics(pred_abs_stack, gt_abs, valid_future_cpu, valid_kp_cpu))
            all_metrics.append(metrics)

            bsz = pred_abs.shape[0]
            for b in range(bsz):
                img = batch[IMAGE_KEY][b].detach().cpu().clamp(0, 1)
                rgb = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                current = batch[CURRENT_KP_KEY][b].detach().cpu().numpy()
                pred_np = pred_abs[b].detach().cpu().numpy()
                gt_np = gt_abs[b].numpy()
                valid_kp = batch[KEY_PAD_MASK_KEY][b].detach().cpu().numpy().astype(bool)
                valid_future = batch[VALID_FUTURE_KEY][b].detach().cpu().numpy().astype(bool)
                draw_prediction_still(rgb, current, pred_np, gt_np, valid_kp, valid_future, out / 'images' / f'sample_{sample_id:05d}.png')
                if args.save_videos:
                    draw_prediction_video(rgb, current, pred_np, gt_np, valid_kp, valid_future, out / 'videos' / f'sample_{sample_id:05d}.mp4')
                sample_id += 1

    summary = {}
    metric_keys = ['l1', 'ade', 'fde']
    if args.num_samples_for_metrics > 1:
        metric_keys.extend(['min_ade', 'min_fde'])
    for key in metric_keys:
        vals = [m[key] for m in all_metrics if not math.isnan(m[key])]
        summary[key] = float(np.mean(vals)) if vals else math.nan
    summary['num_batches'] = len(all_metrics)
    summary['num_rendered_samples'] = sample_id
    (out / 'metrics.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f'[Done] {out}')


if __name__ == '__main__':
    main()
