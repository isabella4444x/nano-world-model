from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import cv2
import numpy as np
import torch
from tqdm.auto import tqdm

from trace_training.extract_pusht import load_seq_lengths, point_schema, pusht_state_to_points, read_rgb_frames
from trace_training.viz import save_selected_keypoints, save_trace_overlay, save_trace_video

DEFAULT_INSTRUCTION = "push T to the goal pose"


def read_video_frames_512(video_path: Path, seq_length: int, image_size: int) -> tuple[np.ndarray, float]:
    frames, fps = read_rgb_frames(video_path, max_frames=seq_length)
    if not frames:
        raise RuntimeError(f"Cannot read frames from {video_path}")
    out = []
    for rgb in frames[:seq_length]:
        if rgb.shape[0] != image_size or rgb.shape[1] != image_size:
            rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        out.append(rgb.astype(np.uint8))
    return np.stack(out, axis=0), fps


def make_training_texts(seq_length: int, instruction: str) -> dict:
    entry = {
        "start_idx": 0,
        "end_idx": int(seq_length) - 1,
        "instruction_1": instruction,
        "instruction_2": instruction,
        "instruction_3": instruction,
    }
    return {"chunk_texts": [entry], "merged_texts": []}


def points_to_xyz(points: torch.Tensor) -> np.ndarray:
    pts = points.float().cpu().numpy().astype(np.float32)
    z = np.zeros((*pts.shape[:-1], 1), dtype=np.float32)
    return np.concatenate([pts, z], axis=-1)


def convert_one(
    *,
    raw_split_dir: Path,
    out_episode_dir: Path,
    episode_index: int,
    history_len: int,
    future_len: int,
    image_size: int,
    select_mode: str,
    manual_density: str,
    dense_agent_points: int,
    dense_block_points: int,
    instruction: str,
    save_visualization: bool,
    save_video: bool,
) -> dict:
    episode_id = f"episode_{episode_index:03d}"
    states = torch.load(raw_split_dir / "states.pth", map_location="cpu").float()
    seq_lengths = load_seq_lengths(raw_split_dir)
    seq_length = int(seq_lengths[episode_index])
    video_path = raw_split_dir / "obses" / f"{episode_id}.mp4"
    images, fps = read_video_frames_512(video_path, seq_length, image_size)
    seq_length = min(seq_length, int(images.shape[0]))

    states_i = states[episode_index : episode_index + 1, :seq_length]
    points, visibility = pusht_state_to_points(
        states_i,
        select_mode=select_mode,
        manual_density=manual_density,
        dense_agent_points=dense_agent_points,
        dense_block_points=dense_block_points,
    )
    points = points[0].float().contiguous()  # [T,P,2] in 512-ish PushT/image coords
    visibility = visibility[0].bool().contiguous()
    xyz = points_to_xyz(points)
    T, P, _ = points.shape

    first_t = int(history_len)
    last_t = int(T) - int(future_len) - 1
    if last_t < first_t:
        raise RuntimeError(f"{episode_id} too short: T={T}, history={history_len}, future={future_len}")
    frame_indices = np.arange(first_t, last_t + 1, dtype=np.int64)
    num_slots = int(frame_indices.shape[0])
    offsets = np.arange(0, (num_slots + 1) * P, P, dtype=np.int64)
    traj = np.zeros((num_slots * P, future_len + 1, 3), dtype=np.float32)
    traj_history = np.zeros((num_slots * P, history_len + 1, 3), dtype=np.float32)
    valid_steps = np.zeros((num_slots * P, future_len + 1), dtype=np.bool_)
    valid_steps_history = np.zeros((num_slots * P, history_len + 1), dtype=np.bool_)
    is_moving = np.ones((num_slots * P,), dtype=np.bool_)

    point_order, entity_ids = point_schema(select_mode, manual_density, dense_agent_points, dense_block_points)
    cluster_template = np.asarray([0 if e == "agent" else 1 for e in entity_ids], dtype=np.int64)
    cluster_ids = np.zeros((num_slots * P,), dtype=np.int64)

    row = 0
    vis_np = visibility.cpu().numpy()
    for t in frame_indices.tolist():
        fut_idx = [t] + list(range(t + 1, t + 1 + future_len))
        hist_idx = [t] + list(range(t - 1, t - history_len - 1, -1))
        for p in range(P):
            traj[row] = xyz[fut_idx, p]
            traj_history[row] = xyz[hist_idx, p]
            valid_steps[row] = vis_np[fut_idx, p]
            valid_steps_history[row] = vis_np[hist_idx, p]
            cluster_ids[row] = cluster_template[p] if p < len(cluster_template) else 1
            row += 1

    samples_dir = out_episode_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_episode_dir / "images.npy", images[:T])
    (out_episode_dir / "curated_training_texts.json").write_text(json.dumps(make_training_texts(T, instruction), indent=2))
    np.save(samples_dir / "frame_indices.npy", frame_indices)
    np.save(samples_dir / "offsets.npy", offsets)
    np.save(samples_dir / "is_moving.npy", is_moving)
    np.save(samples_dir / "traj.npy", traj)
    np.save(samples_dir / "traj_history.npy", traj_history)
    np.save(samples_dir / "valid_steps.npy", valid_steps)
    np.save(samples_dir / "valid_steps_history.npy", valid_steps_history)
    np.save(samples_dir / "cluster_ids.npy", cluster_ids)

    metadata = {
        "episode_id": episode_id,
        "source": "raw dino_wm_data/pusht_noise",
        "raw_split_dir": str(raw_split_dir),
        "video_path": str(video_path),
        "seq_length": int(T),
        "image_size": int(image_size),
        "coord_frame": f"images resized to {image_size}x{image_size}; keypoints in same pixel frame",
        "history_len": int(history_len),
        "future_len": int(future_len),
        "num_slots": int(num_slots),
        "num_points": int(P),
        "select_mode": select_mode,
        "manual_density": manual_density,
        "dense_agent_points": int(dense_agent_points),
        "dense_block_points": int(dense_block_points),
        "point_order": point_order,
        "entity_ids": entity_ids,
        "instruction": instruction,
        "layout": "mu0 TraceExtract-compatible minimal layout",
        "arrays": {
            "images.npy": list(images[:T].shape),
            "samples/frame_indices.npy": list(frame_indices.shape),
            "samples/offsets.npy": list(offsets.shape),
            "samples/is_moving.npy": list(is_moving.shape),
            "samples/traj.npy": list(traj.shape),
            "samples/traj_history.npy": list(traj_history.shape),
            "samples/valid_steps.npy": list(valid_steps.shape),
            "samples/valid_steps_history.npy": list(valid_steps_history.shape),
            "samples/cluster_ids.npy": list(cluster_ids.shape),
        },
    }
    (out_episode_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    if save_visualization:
        viz_dir = out_episode_dir / "visualizations"
        viz_dir.mkdir(exist_ok=True)
        frame_list = [images[i] for i in range(T)]
        save_selected_keypoints(
            points[0],
            viz_dir / "01_selected_keypoints.png",
            rgb=frame_list[0],
            source_image_size=image_size,
            title=f"{episode_id} selected keypoints ({select_mode}/{manual_density})",
        )
        save_trace_overlay(
            points,
            viz_dir / "02_tracks_2d_final.png",
            rgb=frame_list[-1],
            source_image_size=image_size,
            title=f"{episode_id} 2D trace final",
        )
        if save_video:
            save_trace_video(points, viz_dir / "02_tracks_2d.mp4", frames=frame_list, source_image_size=image_size, fps=fps)
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Extract PushT raw dino_wm_data into mu0 TraceExtract-like layout.")
    parser.add_argument("--input-root", default="/root/nano-world-model/data/dino_wm_data/pusht_noise")
    parser.add_argument("--output-root", default="/root/nano-world-model/data/converted_data/pusht_noise/mu0_trace_data")
    parser.add_argument("--split", default="train")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--history-len", type=int, default=8)
    parser.add_argument("--future-len", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--select-mode", default="manual", choices=["manual", "auto"])
    parser.add_argument("--manual-density", default="dense", choices=["sparse", "dense"])
    parser.add_argument("--dense-agent-points", type=int, default=3)
    parser.add_argument("--dense-block-points", type=int, default=6)
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--save-visualization", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-video", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    raw_split_dir = Path(args.input_root) / args.split
    out_split_dir = Path(args.output_root) / args.split
    out_split_dir.mkdir(parents=True, exist_ok=True)
    indices = [int(args.episode_index)] if args.max_episodes is None else list(range(int(args.max_episodes)))
    all_meta = []
    for idx in tqdm(indices, desc=f"mu0_extract:{args.split}"):
        out_episode_dir = out_split_dir / f"episode_{idx:03d}"
        if out_episode_dir.exists() and args.overwrite:
            shutil.rmtree(out_episode_dir)
        if out_episode_dir.exists() and not args.overwrite:
            print(f"[Skip] exists: {out_episode_dir}")
            all_meta.append(json.loads((out_episode_dir / "metadata.json").read_text()))
            continue
        meta = convert_one(
            raw_split_dir=raw_split_dir,
            out_episode_dir=out_episode_dir,
            episode_index=idx,
            history_len=args.history_len,
            future_len=args.future_len,
            image_size=args.image_size,
            select_mode=args.select_mode,
            manual_density=args.manual_density,
            dense_agent_points=args.dense_agent_points,
            dense_block_points=args.dense_block_points,
            instruction=args.instruction,
            save_visualization=bool(args.save_visualization),
            save_video=bool(args.save_video),
        )
        all_meta.append(meta)
        print(json.dumps(meta, indent=2))
    summary = {
        "input_root": str(args.input_root),
        "output_root": str(args.output_root),
        "split": args.split,
        "num_episodes": len(all_meta),
        "episodes": [m["episode_id"] for m in all_meta],
        "select_mode": args.select_mode,
        "manual_density": args.manual_density,
        "dense_agent_points": args.dense_agent_points,
        "dense_block_points": args.dense_block_points,
    }
    (out_split_dir / "metadata.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
