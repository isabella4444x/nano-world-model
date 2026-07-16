"""Closed-loop PushT evaluator for the migrated mask world model.

Unlike ``ge_inferencer.py`` (offline/open-loop), this module feeds predicted
actions into the pymunk PushT simulator and uses the resulting observation for
the next model call.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from runner.ge_inferencer import Inferencer


class PushTEvaluator(Inferencer):
    def _select_memory_frames(self, history_frames, seed):
        """Match the random-history policy used by the training dataset."""
        n_previous = int(self.args.data["train"]["n_previous"])
        history_window = max(
            n_previous,
            int(self.args.data["train"]["sample_n_frames"])
            - int(self.args.data["train"]["action_chunk"]),
        )
        candidates = list(history_frames[-history_window:])
        if len(candidates) < n_previous:
            candidates = [candidates[0]] * (n_previous - len(candidates)) + candidates
        if len(candidates) == n_previous:
            return candidates
        rng = np.random.default_rng(seed)
        earlier = np.sort(rng.choice(len(candidates) - 1, size=n_previous - 1, replace=False))
        return [candidates[index] for index in earlier] + [candidates[-1]]

    def _normalization_stats(self):
        action = self.StatisticInfo["pusht_joint"]
        state = self.StatisticInfo["pusht_state_joint"]
        return (
            np.asarray(action["q01"], dtype=np.float32),
            np.asarray(action["q99"], dtype=np.float32),
            np.asarray(state["q01"], dtype=np.float32),
            np.asarray(state["q99"], dtype=np.float32),
        )

    def _predict_actions(self, pipe, frames, state, seed):
        action_lo, action_hi, state_lo, state_hi = self._normalization_stats()
        image = np.stack(frames, axis=0).astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(3, 0, 1, 2).unsqueeze(0)
        image = (image * 2.0 - 1.0).to(self.device, dtype=self.weight_dtype)

        state = np.asarray(state[:5], dtype=np.float32)
        norm_state = 2.0 * (state - state_lo) / (state_hi - state_lo + 1e-6) - 1.0
        history_state = torch.from_numpy(np.concatenate([np.zeros(2, np.float32), norm_state]))
        history_state = history_state.reshape(1, 1, 7).to(self.device, dtype=self.weight_dtype)

        cached = self.fixed_text_conditions
        with torch.inference_mode():
            pred = pipe.infer(
                image=image,
                prompt=None if cached is not None else self.args.fixed_caption,
                negative_prompt=None if cached is not None else "",
                prompt_embeds=None if cached is None else cached["prompt_embeds"],
                prompt_attention_mask=None if cached is None else cached["prompt_attention_mask"],
                num_inference_steps=self.args.num_inference_step,
                decode_timestep=0.03,
                decode_noise_scale=0.025,
                guidance_scale=1.0,
                height=image.shape[-2],
                width=image.shape[-1],
                n_view=1,
                return_action=True,
                n_prev=self.args.data["train"]["n_previous"],
                chunk=(self.args.data["train"]["chunk"] - 1) // self.TEMPORAL_DOWN_RATIO + 1,
                return_video=False,
                noise_seed=seed,
                action_chunk=self.args.data["train"]["action_chunk"],
                history_action_state=history_state,
                pixel_wise_timestep=self.args.pixel_wise_timestep,
                n_chunk=1,
                action_dim=self.args.diffusion_model["config"]["action_in_channels"],
            )[0]["action"][0, :, :2].float().cpu().numpy()

        actions = action_lo + (pred + 1.0) * 0.5 * (action_hi - action_lo)
        return np.clip(actions, 0.0, 512.0)

    def evaluate(
        self,
        n_episodes=10,
        max_steps=246,
        actions_per_replan=8,
        seed=42,
        success_coverage_threshold=0.8,
        split="val",
        start_episode=0,
    ):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        from environments.pusht.pusht_env import PushTEnv

        if split not in {"train", "val"}:
            raise ValueError(f"split must be train or val, got {split!r}")
        converted_root = Path(
            "/root/nano-world-model/data/converted_data/pusht_noise/mask_data"
        ) / split
        with (converted_root / "meta" / "info.json").open() as handle:
            converted_info = json.load(handle)
        episodes = []
        with (converted_root / "meta" / "episodes.jsonl").open() as handle:
            for line in handle:
                if line.strip():
                    episodes.append(json.loads(line))
        episodes.sort(key=lambda row: int(row["episode_index"]))
        start_episode = int(start_episode)
        if start_episode < 0 or start_episode >= len(episodes):
            raise IndexError(
                f"start_episode {start_episode} outside converted {split} split "
                f"with {len(episodes)} episodes"
            )
        selected = episodes[start_episode : start_episode + int(n_episodes)]
        chunk_size = int(converted_info["chunks_size"])
        for row in selected:
            converted_episode = int(row["episode_index"])
            parquet = (
                converted_root
                / "data"
                / f"chunk-{converted_episode // chunk_size:03d}"
                / f"episode_{converted_episode:06d}.parquet"
            )
            frame = pd.read_parquet(parquet, columns=["source_episode_index"])
            row["source_episode_index"] = int(frame["source_episode_index"].iloc[0])

        raw_root = Path("/root/nano-world-model/data/dino_wm_data/pusht_noise") / split
        initial_states = torch.load(raw_root / "states.pth", map_location="cpu", weights_only=False)
        pipe = self.pipeline_class(
            self.scheduler, self.vae, self.text_encoder, self.tokenizer, self.diffusion_model
        )
        run_dir = Path(self.save_folder)
        rollout_dir = run_dir / "rollouts"
        rollout_dir.mkdir(parents=True, exist_ok=True)
        records = []

        for eval_index, episode_row in enumerate(selected):
            converted_episode = int(episode_row["episode_index"])
            source_episode = int(episode_row["source_episode_index"])
            if source_episode >= len(initial_states):
                raise IndexError(
                    f"converted episode {converted_episode} maps to missing raw "
                    f"{split} episode {source_episode}"
                )
            env = PushTEnv(
                render_size=224,
                reset_to_state=initial_states[source_episode, 0].numpy(),
                relative=False,
                action_scale=1,
                with_velocity=False,
                with_target=True,
            )
            env.seed(seed + converted_episode)
            obs, state = env.reset()
            history_frames = [obs["visual"].copy()]
            video_frames = [obs["visual"].copy()]
            max_coverage = 0.0
            total_reward = 0.0
            steps = 0

            while steps < max_steps and max_coverage < success_coverage_threshold:
                noise_seed = seed + converted_episode + steps
                frames = self._select_memory_frames(history_frames, noise_seed)
                actions = self._predict_actions(pipe, frames, state, noise_seed)
                for action in actions[:actions_per_replan]:
                    obs, reward, _, info = env.step(action)
                    state = info["state"]
                    max_coverage = max(max_coverage, float(info["max_coverage"]))
                    total_reward += float(reward)
                    history_frames.append(obs["visual"].copy())
                    video_frames.append(obs["visual"].copy())
                    steps += 1
                    if steps >= max_steps or max_coverage >= success_coverage_threshold:
                        break

            success = bool(max_coverage >= success_coverage_threshold)
            video_path = rollout_dir / (
                f"{split}_episode_{converted_episode:06d}_source_{source_episode:06d}_"
                f"{'success' if success else 'failure'}.mp4"
            )
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (224, 224))
            for frame in video_frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()
            env.close()
            record = {
                "eval_index": eval_index,
                "split": split,
                "converted_episode_index": converted_episode,
                "source_episode_index": source_episode,
                "success": success,
                "steps": steps,
                "max_coverage": max_coverage,
                "max_normalized_reward": min(max_coverage / env.success_threshold, 1.0),
                "success_coverage_threshold": success_coverage_threshold,
                "strict_success_at_0_95_coverage": bool(max_coverage >= env.success_threshold),
                "total_reward": total_reward,
                "video": str(video_path),
            }
            records.append(record)
            print(json.dumps(record))

        summary = {
            "timestamp": datetime.now().isoformat(),
            "split": split,
            "start_episode": start_episode,
            "n_episodes": len(records),
            "successes": sum(row["success"] for row in records),
            "success_rate": sum(row["success"] for row in records) / max(len(records), 1),
            "success_coverage_threshold": success_coverage_threshold,
            "strict_success_rate_at_0_95_coverage": sum(
                row["strict_success_at_0_95_coverage"] for row in records
            ) / max(len(records), 1),
            "mean_max_coverage": float(np.mean([row["max_coverage"] for row in records])),
            "episodes": records,
        }
        (run_dir / "eval_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return summary
