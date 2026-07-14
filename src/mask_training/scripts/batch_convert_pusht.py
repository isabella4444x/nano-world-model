#!/usr/bin/env python3
"""Batch-convert PushT train/val episodes for mask-world-model training."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from .convert_pusht_single import (
        DEFAULT_INPUT,
        DEFAULT_OUTPUT,
        convert_episode,
        episode_files,
        load_split_tensors,
        refresh_metadata,
    )
except ImportError:
    from convert_pusht_single import (
        DEFAULT_INPUT,
        DEFAULT_OUTPUT,
        convert_episode,
    episode_files,
    load_split_tensors,
    refresh_metadata,
    )


def statistics(dataset_root: Path, domain: str = "pusht", action_space: str = "joint") -> Path:
    actions, states, deltas = [], [], []
    for path in sorted((dataset_root / "data").glob("chunk-*/episode_*.parquet")):
        frame = pd.read_parquet(path, columns=["actions", "state"])
        episode_actions = np.stack(frame["actions"].to_list()).astype(np.float32)
        actions.append(episode_actions)
        states.append(np.stack(frame["state"].to_list()).astype(np.float32))
        if len(episode_actions) > 1:
            deltas.append(episode_actions[1:] - episode_actions[:-1])
    if not actions:
        raise ValueError(f"no parquet episodes under {dataset_root}")
    actions = np.concatenate(actions)
    states = np.concatenate(states)
    deltas = np.concatenate(deltas) if deltas else np.zeros((1, actions.shape[-1]), dtype=np.float32)

    def summary(x: np.ndarray) -> dict[str, list[float]]:
        return {
            "mean": x.mean(axis=0).tolist(),
            "std": x.std(axis=0).tolist(),
            "q99": np.percentile(x, 99, axis=0).tolist(),
            "q01": np.percentile(x, 1, axis=0).tolist(),
        }

    result = {
        f"{domain}_{action_space}": summary(actions),
        f"{domain}_delta_{action_space}": summary(deltas),
        f"{domain}_state_{action_space}": summary(states),
    }
    output = dataset_root / "statistics.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_root", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--splits", nargs="+", choices=["train", "val"], default=["train", "val"])
    parser.add_argument("--num_episodes", type=int, default=None, help="maximum episodes per selected split")
    parser.add_argument("--start_episode", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--reset", action="store_true", help="remove selected converted splits first")
    parser.add_argument(
        "--include_goal", action=argparse.BooleanOptionalAction, default=True,
        help="include the static green goal (default: true; use --no-include_goal for ablation)",
    )
    args = parser.parse_args()

    for split in args.splits:
        dataset_root = args.output_root / split
        if args.reset and dataset_root.exists():
            shutil.rmtree(dataset_root)
        videos = episode_files(args.input_root, split)
        split_tensors = load_split_tensors(args.input_root, split)
        total = len(videos)
        stop = total if args.num_episodes is None else min(total, args.start_episode + args.num_episodes)
        selected = range(args.start_episode, stop)
        for output_index, source_index in enumerate(tqdm(selected, desc=f"convert {split}")):
            convert_episode(
                input_root=args.input_root,
                split=split,
                source_episode_index=source_index,
                dataset_root=dataset_root,
                output_episode_index=output_index,
                overwrite=args.overwrite,
                save_preview=output_index < 4,
                split_tensors=split_tensors,
                videos=videos,
                update_metadata=False,
                include_goal=args.include_goal,
            )
        refresh_metadata(dataset_root)
        stats = statistics(dataset_root)
        print(f"{split}: {stop - args.start_episode} episodes; statistics: {stats}")


if __name__ == "__main__":
    main()
