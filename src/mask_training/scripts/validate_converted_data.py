#!/usr/bin/env python3
"""Check converted metadata/parquet and exercise the exact training loader."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.pusht_dataset import CustomLeRobotDataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    args = parser.parse_args()
    root = args.dataset_root
    info = json.loads((root / "meta" / "info.json").read_text())
    first = sorted((root / "data").glob("chunk-*/episode_*.parquet"))[0]
    frame = pd.read_parquet(first)
    mask = frame["image_mask"].iloc[0]
    assert isinstance(mask, dict) and mask.get("bytes"), "image_mask is not embedded image bytes"

    ds = CustomLeRobotDataset(
        data_roots=[str(root)], domains=["pusht"], sample_size=[224, 224],
        sample_n_frames=100, preprocess="resize", valid_cam=["image"],
        valid_cam_mask=["image_mask"], chunk=9, action_chunk=36, n_previous=4,
        previous_pick_mode="uniform", random_crop=False, ignore_seek=False,
        action_type="absolute", action_space="joint",
        stat_file=str(root / "statistics.json"), state_key="state",
        action_key="actions", extra_parquet_index=False,
    )
    sample = ds[0]
    assert tuple(sample["video"].shape) == (3, 1, 13, 224, 224)
    assert tuple(sample["actions"].shape) == (40, 7)
    assert tuple(sample["state"].shape) == (1, 7)
    print(json.dumps({
        "episodes": info["total_episodes"], "frames": info["total_frames"],
        "parquet": str(first), "video_shape": list(sample["video"].shape),
        "actions_shape": list(sample["actions"].shape),
        "state_shape": list(sample["state"].shape),
        "video_range": [float(sample["video"].min()), float(sample["video"].max())],
    }, indent=2))


if __name__ == "__main__":
    main()
