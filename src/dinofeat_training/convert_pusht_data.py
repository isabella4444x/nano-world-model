#!/usr/bin/env python3
"""Validate or materialize PushT data in the dino_wm training layout."""

from __future__ import annotations

import argparse
import os
import pickle
import shutil
from pathlib import Path

import torch

REQUIRED_FILES = (
    "states.pth",
    "rel_actions.pth",
    "abs_actions.pth",
    "velocities.pth",
    "seq_lengths.pkl",
)


def _link_or_copy(src: Path, dst: Path, mode: str, overwrite: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        os.symlink(src, dst, target_is_directory=src.is_dir())
    elif src.is_dir():
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)


def _validate_split(split_dir: Path, split: str, check_video_names: bool) -> dict:
    missing = [name for name in REQUIRED_FILES if not (split_dir / name).exists()]
    obses = split_dir / "obses"
    if not obses.is_dir():
        missing.append("obses/")
    if missing:
        raise FileNotFoundError(f"{split} split is missing: {missing} under {split_dir}")

    states = torch.load(split_dir / "states.pth", map_location="cpu")
    rel_actions = torch.load(split_dir / "rel_actions.pth", map_location="cpu")
    abs_actions = torch.load(split_dir / "abs_actions.pth", map_location="cpu")
    velocities = torch.load(split_dir / "velocities.pth", map_location="cpu")
    with open(split_dir / "seq_lengths.pkl", "rb") as f:
        seq_lengths = pickle.load(f)

    n = len(seq_lengths)
    for name, tensor in (
        ("states", states),
        ("rel_actions", rel_actions),
        ("abs_actions", abs_actions),
        ("velocities", velocities),
    ):
        if tensor.shape[0] < n:
            raise ValueError(f"{split}/{name}.pth has {tensor.shape[0]} rollouts, expected at least {n}")

    if check_video_names:
        missing_videos = [i for i in range(n) if not (obses / f"episode_{i:03d}.mp4").exists()]
        if missing_videos:
            preview = missing_videos[:10]
            raise FileNotFoundError(f"{split}/obses is missing episode videos for indices {preview}")

    return {
        "split": split,
        "rollouts": n,
        "states_shape": tuple(states.shape),
        "actions_shape": tuple(rel_actions.shape),
        "velocities_shape": tuple(velocities.shape),
        "videos": len(list(obses.glob("*.mp4"))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/root/nano-world-model/data/dino_wm_data/pusht_noise"))
    parser.add_argument("--output-root", type=Path, default=None, help="If set, copy or symlink input into this training layout.")
    parser.add_argument("--mode", choices=("symlink", "copy"), default="symlink")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-check-video-names", action="store_true")
    args = parser.parse_args()

    source_root = args.input_root.resolve()
    target_root = args.output_root.resolve() if args.output_root else source_root

    if args.output_root:
        for split in args.splits:
            src_split = source_root / split
            dst_split = target_root / split
            if not src_split.is_dir():
                raise FileNotFoundError(src_split)
            for name in REQUIRED_FILES + ("obses",):
                _link_or_copy(src_split / name, dst_split / name, args.mode, args.overwrite)
            optional_shapes = src_split / "shapes.pkl"
            if optional_shapes.exists():
                _link_or_copy(optional_shapes, dst_split / "shapes.pkl", args.mode, args.overwrite)

    for split in args.splits:
        summary = _validate_split(target_root / split, split, not args.no_check_video_names)
        print(summary)
    print(f"PushT dino_wm layout ready: {target_root}")


if __name__ == "__main__":
    main()
