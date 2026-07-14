#!/usr/bin/env python3
"""Run closed-loop PushT simulator evaluation for a Stage-2 checkpoint."""
import argparse
import sys

sys.path[:0] = ["/root/nano-world-model/src/mask_training", "/root/nano-world-model/src"]
from runner.pusht_evaluator import PushTEvaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument(
        "--config",
        default="/root/nano-world-model/src/mask_training/configs/pusht/stage2_action.yaml",
    )
    parser.add_argument(
        "--output_dir",
        default="/root/nano-world-model/data/results/mask_training/pusht/eval",
    )
    parser.add_argument("--n_episodes", type=int, default=10)
    parser.add_argument("--max_steps", type=int, default=246)
    parser.add_argument("--actions_per_replan", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    runner = PushTEvaluator(args.config, output_dir=args.output_dir)
    runner.args.load_weights = True
    runner.args.load_diffusion_model_weights = True
    runner.args.diffusion_model["model_path"] = args.checkpoint
    runner.prepare_models()
    runner.evaluate(args.n_episodes, args.max_steps, args.actions_per_replan, args.seed)


if __name__ == "__main__":
    main()
