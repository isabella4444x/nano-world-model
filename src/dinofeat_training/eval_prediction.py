import argparse
import json
import os
import sys
from pathlib import Path

import imageio
import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf, open_dict
from torchvision import utils as tv_utils

DINOWM_DIR = Path(__file__).resolve().parent
NANO_SRC_DIR = DINOWM_DIR.parent
for _path in (str(NANO_SRC_DIR), str(DINOWM_DIR)):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import hydra
from plan import _checkpoint_filename, _resolve_model_path, load_model
from utils import seed


def to_uint8_chw(x):
    x = x.detach().cpu()
    if x.min() < 0:
        x = (x.clamp(-1, 1) + 1) / 2
    else:
        x = x.clamp(0, 1)
    return (x * 255).byte()


def write_side_by_side_video(gt, pred, filename, fps=8):
    writer = imageio.get_writer(str(filename), fps=fps)
    for t in range(gt.shape[0]):
        gt_frame = rearrange(to_uint8_chw(gt[t]).numpy(), 'c h w -> h w c')
        pred_frame = rearrange(to_uint8_chw(pred[t]).numpy(), 'c h w -> h w c')
        writer.append_data(np.concatenate([gt_frame, pred_frame], axis=1))
    writer.close()


def write_gt_video(gt, filename, fps=8):
    writer = imageio.get_writer(str(filename), fps=fps)
    for t in range(gt.shape[0]):
        frame = rearrange(to_uint8_chw(gt[t]).numpy(), 'c h w -> h w c')
        writer.append_data(frame)
    writer.close()


def high_level_actions(act, frameskip, horizon):
    # Dataset actions are normalized low-level actions. Pack every frameskip steps
    # into the high-level action format used by the DINO world model.
    act = act[: horizon * frameskip]
    return rearrange(act, '(h f) d -> h (f d)', f=frameskip)


def sample_segment(dset, traj_idx, offset, frameskip, horizon):
    obs, act, state, info = dset[traj_idx]
    max_offset = obs['visual'].shape[0] - horizon * frameskip - 1
    if max_offset < 0:
        raise ValueError(f'trajectory {traj_idx} is too short for horizon={horizon}, frameskip={frameskip}')
    if offset is None:
        offset = np.random.randint(0, max_offset + 1)
    obs_seg = {k: v[offset : offset + horizon * frameskip + 1 : frameskip] for k, v in obs.items()}
    act_seg = high_level_actions(act[offset : offset + horizon * frameskip], frameskip, horizon)
    state_seg = state[offset : offset + horizon * frameskip + 1 : frameskip]
    return obs_seg, act_seg, state_seg, info, offset


def main():
    parser = argparse.ArgumentParser(description='Open-loop dataset-action prediction eval for DINO feature world model.')
    parser.add_argument('--ckpt-base-path', default='/root/nano-world-model/data/results/dinofeat_training')
    parser.add_argument('--model-name', default='pusht')
    parser.add_argument('--model-epoch', default='latest')
    parser.add_argument('--split', default='valid', choices=['train', 'valid'])
    parser.add_argument('--n-samples', type=int, default=5)
    parser.add_argument('--horizon', type=int, default=10, help='High-level action horizon; each step contains frameskip low-level actions.')
    parser.add_argument('--traj-idx', type=int, default=None)
    parser.add_argument('--offset', type=int, default=None)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-dir', default='/root/nano-world-model/data/results/dinofeat_training/predict_outputs')
    parser.add_argument('--dataset-dir', default='/root/nano-world-model/data/dino_wm_data')
    parser.add_argument('--n-rollout', type=int, default=None, help='Override cfg.env.dataset.n_rollout for faster eval.')
    args = parser.parse_args()

    seed(args.seed)
    os.environ.setdefault('DATASET_DIR', args.dataset_dir)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_path = _resolve_model_path(args.ckpt_base_path, args.model_name, args.model_epoch)
    cfg = OmegaConf.load(model_path / 'hydra.yaml')
    if args.n_rollout is not None:
        OmegaConf.set_struct(cfg, False)
        cfg.env.dataset.n_rollout = args.n_rollout
        OmegaConf.set_struct(cfg, True)
    _, traj_dsets = hydra.utils.call(
        cfg.env.dataset,
        num_hist=cfg.num_hist,
        num_pred=cfg.num_pred,
        frameskip=cfg.frameskip,
    )
    dset = traj_dsets[args.split]
    model_ckpt = model_path / 'checkpoints' / _checkpoint_filename(args.model_epoch)
    model = load_model(model_ckpt, cfg, cfg.num_action_repeat, device=device)
    model.eval()

    out_dir = Path(args.output_dir) / f'{model_path.parent.name}_{model_path.name}_{args.split}_h{args.horizon}'
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = []
    min_len = args.horizon * cfg.frameskip + 1
    if hasattr(dset, 'seq_lengths'):
        valid_indices = [i for i, length in enumerate(dset.seq_lengths) if length >= min_len]
    else:
        valid_indices = [i for i in range(len(dset)) if dset.get_seq_length(i) >= min_len]
    if not valid_indices:
        raise ValueError('No trajectory is long enough for this horizon.')

    for sample_id in range(args.n_samples):
        traj_idx = args.traj_idx if args.traj_idx is not None else int(np.random.choice(valid_indices))
        obs, actions, states, info, offset = sample_segment(
            dset, traj_idx, args.offset, cfg.frameskip, args.horizon
        )
        obs_b = {k: v.unsqueeze(0).to(device) for k, v in obs.items()}
        actions_b = actions.unsqueeze(0).to(device)
        obs_0 = {k: v[:, : cfg.num_hist] for k, v in obs_b.items()}

        with torch.no_grad():
            z_pred, _ = model.rollout(obs_0, actions_b)
            z_gt = model.encode_obs(obs_b)

        pred_final = {k: v[:, -1:] for k, v in z_pred.items()}
        gt_final = {k: v[:, -1:] for k, v in z_gt.items()}
        visual_mse = torch.mean((pred_final['visual'] - gt_final['visual']) ** 2).item()
        proprio_mse = torch.mean((pred_final['proprio'] - gt_final['proprio']) ** 2).item()
        entry = {
            'sample_id': sample_id,
            'traj_idx': traj_idx,
            'offset': int(offset),
            'visual_feature_mse_final': visual_mse,
            'proprio_feature_mse_final': proprio_mse,
            'has_decoder': model.decoder is not None,
        }
        metrics.append(entry)

        gt_visual = obs_b['visual'][0].detach().cpu()
        if model.decoder is not None:
            with torch.no_grad():
                pred_obs, _ = model.decode_obs(z_pred)
            pred_visual = pred_obs['visual'][0].detach().cpu()
            write_side_by_side_video(gt_visual, pred_visual, out_dir / f'sample_{sample_id:03d}_gt_left_pred_right.mp4')
            strip = torch.cat([gt_visual, pred_visual], dim=0)
            tv_utils.save_image(strip, out_dir / f'sample_{sample_id:03d}_gt_then_pred.png', nrow=gt_visual.shape[0], normalize=True)
        else:
            write_gt_video(gt_visual, out_dir / f'sample_{sample_id:03d}_gt_only_no_decoder.mp4')
            tv_utils.save_image(gt_visual, out_dir / f'sample_{sample_id:03d}_gt_only_no_decoder.png', nrow=gt_visual.shape[0], normalize=True)

    summary = {
        'model_path': str(model_path),
        'model_epoch': args.model_epoch,
        'split': args.split,
        'horizon': args.horizon,
        'frameskip': cfg.frameskip,
        'num_hist': cfg.num_hist,
        'has_decoder': model.decoder is not None,
        'mean_visual_feature_mse_final': float(np.mean([m['visual_feature_mse_final'] for m in metrics])),
        'mean_proprio_feature_mse_final': float(np.mean([m['proprio_feature_mse_final'] for m in metrics])),
        'n_rollout_override': args.n_rollout,
        'samples': metrics,
    }
    with open(out_dir / 'metrics.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    if model.decoder is None:
        print('NOTE: checkpoint has no decoder; saved GT-only videos and feature metrics, not RGB predictions.')
    print(f'Wrote outputs to {out_dir}')


if __name__ == '__main__':
    main()
