#!/usr/bin/env python3
"""Convert one dino-wm PushT episode to the mask-training data layout.

The output is intentionally LeRobot-like (meta JSONL + one parquet per
episode), but does not require the lerobot package. RGB and semantic-mask PNG
bytes are stored directly in parquet because that is the representation the
MWM training loader consumes.
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from decord import VideoReader, cpu
from PIL import Image


DEFAULT_INPUT = Path("/root/nano-world-model/data/dino_wm_data/pusht_noise")
DEFAULT_OUTPUT = Path("/root/nano-world-model/data/converted_data/pusht_noise/mask_data")
TASK = "push the T-shaped block into the green target area"
CHUNK_SIZE = 1000

# Fixed semantic palette. Background is black.
AGENT_COLOR = np.array([0, 255, 255], dtype=np.uint8)  # cyan
BLOCK_COLOR = np.array([255, 255, 0], dtype=np.uint8)  # yellow
GOAL_COLOR = np.array([0, 255, 0], dtype=np.uint8)  # green


def episode_files(input_root: Path, split: str) -> list[Path]:
    def episode_id(path: Path) -> int:
        return int(path.stem.rsplit("_", 1)[1])

    return sorted((input_root / split / "obses").glob("episode_*.mp4"), key=episode_id)


def semantic_mask(rgb: np.ndarray, include_goal: bool = True) -> np.ndarray:
    """Extract PushT semantics robustly from the simulator's flat colors.

    The source videos are lossy MP4, so exact RGB equality is not reliable.
    Channel-difference rules separate the green goal, blue agent and
    blue-gray T block while rejecting the neutral border/background.
    """
    x = rgb.astype(np.int16)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]

    goal = (g > 145) & ((g - r) > 28) & ((g - b) > 24)
    agent = (b > 120) & ((b - r) > 45) & ((b - g) > 25)
    block = (
        (r > 70)
        & (r < 215)
        & ((b - r) > 17)
        & ((b - g) > 7)
        & ~agent
    )

    kernel = np.ones((3, 3), np.uint8)
    goal = cv2.morphologyEx(goal.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    agent = cv2.morphologyEx(agent.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    block = cv2.morphologyEx(block.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)

    out = np.zeros_like(rgb, dtype=np.uint8)
    if include_goal:
        out[goal] = GOAL_COLOR
    out[block] = BLOCK_COLOR
    out[agent] = AGENT_COLOR
    return out


def png_feature(image: np.ndarray) -> dict[str, object]:
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG", optimize=False)
    return {"bytes": buf.getvalue(), "path": None}


def load_split_tensors(input_root: Path, split: str):
    root = input_root / split
    with (root / "seq_lengths.pkl").open("rb") as f:
        lengths = [int(x) for x in pickle.load(f)]
    actions = torch.load(root / "abs_actions.pth", map_location="cpu", weights_only=False)
    states = torch.load(root / "states.pth", map_location="cpu", weights_only=False)
    return lengths, actions, states


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def refresh_metadata(dataset_root: Path) -> None:
    records = []
    for parquet in sorted((dataset_root / "data").glob("chunk-*/episode_*.parquet")):
        frame = pd.read_parquet(parquet, columns=["episode_index", "frame_index"])
        if frame.empty:
            continue
        records.append(
            {
                "episode_index": int(frame["episode_index"].iloc[0]),
                "tasks": [TASK],
                "length": int(len(frame)),
            }
        )
    records.sort(key=lambda row: row["episode_index"])
    write_jsonl(dataset_root / "meta" / "tasks.jsonl", [{"task_index": 0, "task": TASK}])
    write_jsonl(dataset_root / "meta" / "episodes.jsonl", records)
    total_chunks = max((row["episode_index"] // CHUNK_SIZE + 1 for row in records), default=0)
    info = {
        "codebase_version": "nano-world-model-mask-training-v1",
        "robot_type": "pusht",
        "fps": 10,
        "total_episodes": len(records),
        "total_frames": sum(row["length"] for row in records),
        "total_chunks": total_chunks,
        "chunks_size": CHUNK_SIZE,
        "features": {
            "image": {"dtype": "image", "shape": [224, 224, 3]},
            "image_mask": {"dtype": "image", "shape": [224, 224, 3]},
            "actions": {"dtype": "float32", "shape": [2]},
            "state": {"dtype": "float32", "shape": [5]},
        },
    }
    (dataset_root / "meta" / "info.json").write_text(json.dumps(info, indent=2) + "\n")


def convert_episode(
    input_root: Path,
    split: str,
    source_episode_index: int,
    dataset_root: Path,
    output_episode_index: int,
    overwrite: bool = False,
    save_preview: bool = True,
    split_tensors=None,
    videos: list[Path] | None = None,
    update_metadata: bool = True,
    include_goal: bool = True,
) -> Path:
    videos = episode_files(input_root, split) if videos is None else videos
    if source_episode_index < 0 or source_episode_index >= len(videos):
        raise IndexError(f"episode index {source_episode_index} outside [0, {len(videos)})")
    lengths, actions, states = load_split_tensors(input_root, split) if split_tensors is None else split_tensors
    video_path = videos[source_episode_index]
    reader = VideoReader(str(video_path), ctx=cpu(0))
    length = min(lengths[source_episode_index], len(reader))
    if length <= 0:
        raise ValueError(f"empty episode: {video_path}")

    chunk = output_episode_index // CHUNK_SIZE
    output = dataset_root / "data" / f"chunk-{chunk:03d}" / f"episode_{output_episode_index:06d}.parquet"
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} exists; pass --overwrite to replace it")
    output.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    preview_rgb = preview_mask = None
    for t in range(length):
        rgb = reader[t].asnumpy()
        mask = semantic_mask(rgb, include_goal=include_goal)
        if t == 0:
            preview_rgb, preview_mask = rgb, mask
        rows.append(
            {
                "image": png_feature(rgb),
                "image_mask": png_feature(mask),
                "state": states[source_episode_index, t].to(torch.float32).numpy(),
                "actions": actions[source_episode_index, t].to(torch.float32).numpy(),
                "task": TASK,
                "timestamp": np.float32(t / 10.0),
                "frame_index": np.int64(t),
                "episode_index": np.int64(output_episode_index),
                "source_episode_index": np.int64(source_episode_index),
                "index": np.int64(t),
            }
        )
    pd.DataFrame(rows).to_parquet(output, index=False)

    if save_preview and preview_rgb is not None:
        preview_dir = dataset_root / "previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        canvas = np.concatenate([preview_rgb, preview_mask], axis=1)
        Image.fromarray(canvas).save(preview_dir / f"episode_{output_episode_index:06d}.png")
    mask_config = {
        "mask_source": "pusht_rgb_color_segmentation",
        "objects_of_interest": ["agent", "moving_t_block"] + (["goal_region"] if include_goal else []),
        "include_goal": bool(include_goal),
        "palette_rgb": {
            "background": [0, 0, 0],
            "agent": AGENT_COLOR.tolist(),
            "moving_t_block": BLOCK_COLOR.tolist(),
            **({"goal_region": GOAL_COLOR.tolist()} if include_goal else {}),
        },
    }
    (dataset_root / "meta").mkdir(parents=True, exist_ok=True)
    (dataset_root / "meta" / "mask_config.json").write_text(json.dumps(mask_config, indent=2) + "\n")
    if update_metadata:
        refresh_metadata(dataset_root)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_root", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--episode_index", type=int, default=0, help="zero-based episode in the source tensors")
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output_split", default="single")
    parser.add_argument("--output_episode_index", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--reset_output_split", action="store_true")
    parser.add_argument(
        "--include_goal",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="supervise the static green goal region (default: true; use --no-include_goal for ablation)",
    )
    args = parser.parse_args()

    dataset_root = args.output_root / args.output_split
    if args.reset_output_split and dataset_root.exists():
        shutil.rmtree(dataset_root)
    output = convert_episode(
        input_root=args.input_root,
        split=args.split,
        source_episode_index=args.episode_index,
        dataset_root=dataset_root,
        output_episode_index=args.output_episode_index,
        overwrite=args.overwrite,
        include_goal=args.include_goal,
    )
    print(f"converted {args.split} episode {args.episode_index} -> {output}")


if __name__ == "__main__":
    main()
