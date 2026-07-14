#!/usr/bin/env python3
"""Create the same static loss/LR plot used by mask-world-model."""
import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_log(path):
    patterns = (
        # tqdm output: "Training steps: 100%|...| 20/100000 [..., loss=..., lr=...]"
        re.compile(r"Training steps:[^\r\n]*?\|\s*(\d+)/\d+\s*\[[^\r\n]*?loss=([\d.eE+-]+),\s*lr=([\d.eE+-]+)"),
        # Older plain-text logger output.
        re.compile(r"Training steps:\s+(\d+)/\d+\s+\[.*?\]\s+loss=([\d.eE+-]+),\s*lr=([\d.eE+-]+)"),
    )
    rows = {}
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    for pattern in patterns:
        for match in pattern.finditer(text):
            step, loss, lr = map(float, match.groups())
            rows[int(step)] = (step, loss, lr)
    if not rows:
        raise SystemExit(f"No training loss rows found in {path}")
    return np.asarray([rows[key] for key in sorted(rows)]).T


def smooth(values, window):
    if window <= 1 or len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="same")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_file", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--smooth", type=int, default=0)
    args = parser.parse_args()
    steps, losses, lrs = parse_log(args.log_file)
    output_dir = args.output_dir or args.log_file.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    axes[0].plot(steps, losses, alpha=.3 if args.smooth else 1, label="raw loss")
    if args.smooth:
        axes[0].plot(steps, smooth(losses, args.smooth), label=f"smoothed ({args.smooth})")
    axes[0].set(title="Training Loss", xlabel="Step", ylabel="Loss")
    axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(steps, lrs, color="green")
    axes[1].set(title="Learning Rate", xlabel="Step", ylabel="LR", yscale="log")
    axes[1].grid(alpha=.3)
    fig.tight_layout()
    output = output_dir / "loss_plot.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(output)


if __name__ == "__main__":
    main()
