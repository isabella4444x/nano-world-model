from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


MANUAL_POINT_ORDER = ["round_ball_agent", "t_block_left_tip", "t_block_right_tip", "t_block_stem_tip"]
MANUAL_ENTITY_IDS = ["agent", "t_block", "t_block", "t_block"]
AUTO_POINT_ORDER = ["round_ball_agent"] + [f"t_block_{i}" for i in range(9)]
AUTO_ENTITY_IDS = ["agent"] + ["t_block"] * 9


def _farthest_point_sample(points: torch.Tensor, k: int) -> torch.Tensor:
    """Deterministic FPS over [N,2] local object points."""
    if points.numel() == 0:
        raise ValueError("Cannot FPS an empty point set")
    k = int(min(k, points.shape[0]))
    selected = [0]
    dist = torch.full((points.shape[0],), float("inf"), dtype=points.dtype)
    for _ in range(1, k):
        last = points[selected[-1]]
        dist = torch.minimum(dist, ((points - last) ** 2).sum(dim=-1))
        selected.append(int(torch.argmax(dist).item()))
    return points[torch.tensor(selected, dtype=torch.long)]


def _agent_dense_template(num_points: int, radius: float = 14.0) -> torch.Tensor:
    grid = torch.linspace(-radius, radius, steps=17)
    xx, yy = torch.meshgrid(grid, grid, indexing="xy")
    pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    pts = pts[(pts.square().sum(dim=-1) <= radius * radius)]
    return _farthest_point_sample(pts, num_points)


def _t_block_dense_template(num_points: int) -> torch.Tensor:
    # PushT-specific dense manual template on the moving grey T block.
    # For the requested 6 T-block points we use stable interior/centerline points:
    # horizontal bar left/center/right + vertical stem upper/middle/lower.
    # These are intentionally less extreme than the sparse semantic endpoints so
    # the first-frame overlay stays on the visible block body instead of drifting
    # to uncertain contour/outside pixels.
    if int(num_points) == 6:
        return torch.tensor(
            [
                [-42.0, 15.0], [0.0, 15.0], [42.0, 15.0],
                [0.0, 38.0], [0.0, 76.0], [0.0, 108.0],
            ],
            dtype=torch.float32,
        )
    xs = torch.arange(-48.0, 48.1, 6.0)
    ys = torch.arange(-6.0, 108.1, 6.0)
    xx, yy = torch.meshgrid(xs, ys, indexing="xy")
    pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    horizontal = (pts[:, 0].abs() <= 48.0) & (pts[:, 1] >= 0.0) & (pts[:, 1] <= 24.0)
    vertical = (pts[:, 0].abs() <= 12.0) & (pts[:, 1] >= 24.0) & (pts[:, 1] <= 108.0)
    pts = pts[horizontal | vertical]
    return _farthest_point_sample(pts, num_points)


def point_schema(
    select_mode: str,
    manual_density: str = "sparse",
    dense_agent_points: int = 10,
    dense_block_points: int = 20,
) -> tuple[list[str], list[str]]:
    if select_mode == "manual":
        if manual_density == "sparse":
            return MANUAL_POINT_ORDER, MANUAL_ENTITY_IDS
        if manual_density == "dense":
            names = [f"round_ball_agent_{i}" for i in range(int(dense_agent_points))]
            names += [f"t_block_{i}" for i in range(int(dense_block_points))]
            entities = ["agent"] * int(dense_agent_points) + ["t_block"] * int(dense_block_points)
            return names, entities
        raise ValueError(f"Unknown manual_density={manual_density!r}; expected 'sparse' or 'dense'")
    if select_mode == "auto":
        return AUTO_POINT_ORDER, AUTO_ENTITY_IDS
    raise ValueError(f"Unknown select_mode={select_mode!r}; expected 'manual' or 'auto'")


def load_seq_lengths(path: Path) -> torch.Tensor:
    pth = path / "seq_lengths.pth"
    pkl = path / "seq_lengths.pkl"
    if pth.exists():
        seq = torch.load(pth, map_location="cpu")
    elif pkl.exists():
        with open(pkl, "rb") as f:
            seq = pickle.load(f)
    else:
        raise FileNotFoundError(f"Missing seq_lengths in {path}")
    return torch.as_tensor(seq, dtype=torch.long)


def pusht_state_to_points(
    states: torch.Tensor,
    select_mode: str = "manual",
    manual_density: str = "sparse",
    dense_agent_points: int = 10,
    dense_block_points: int = 20,
) -> tuple[torch.Tensor, torch.Tensor]:
    s = states.float()
    if s.ndim == 2:
        s = s.unsqueeze(0)
    if s.shape[-1] < 5:
        raise ValueError(f"PushT state dim must be >=5, got {tuple(s.shape)}")
    agent = s[..., 0:2]
    block_xy = s[..., 2:4]
    theta = s[..., 4]

    if select_mode == "manual" and manual_density == "sparse":
        agent_local = None
        block_local = torch.tensor(
            [[-60.0, 15.0], [60.0, 15.0], [0.0, 120.0]],
            dtype=s.dtype,
        )
    elif select_mode == "manual" and manual_density == "dense":
        agent_local = _agent_dense_template(int(dense_agent_points)).to(dtype=s.dtype)
        block_local = _t_block_dense_template(int(dense_block_points)).to(dtype=s.dtype)
    elif select_mode == "auto":
        agent_local = None
        block_local = torch.tensor(
            [
                [-45.0, -15.0], [-15.0, -15.0], [15.0, -15.0], [45.0, -15.0],
                [-15.0, 15.0], [0.0, 15.0], [15.0, 15.0],
                [0.0, 45.0], [0.0, -45.0],
            ],
            dtype=s.dtype,
        )
    else:
        raise ValueError("select_mode/manual_density must be manual+sparse, manual+dense, or auto")

    c, sn = torch.cos(theta), torch.sin(theta)
    rot = torch.stack(
        [torch.stack([c, -sn], dim=-1), torch.stack([sn, c], dim=-1)],
        dim=-2,
    )
    block = torch.einsum("pd,ntkd->ntpk", block_local, rot) + block_xy.unsqueeze(-2)
    if agent_local is None:
        agent_pts = agent.unsqueeze(-2)
    else:
        agent_pts = agent.unsqueeze(-2) + agent_local.view(1, 1, -1, 2)
    pts = torch.cat([agent_pts, block], dim=-2)
    visible = torch.ones(pts.shape[:-1], dtype=torch.bool)
    return pts.contiguous(), visible


def read_rgb_frame(video_path: Path, frame_idx: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_rgb_frames(video_path: Path, max_frames: int | None = None) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], 15.0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    frames: list[np.ndarray] = []
    while True:
        if max_frames is not None and len(frames) >= int(max_frames):
            break
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, fps


def write_single_episode(
    *,
    episode_id: str,
    video_path: Path | None,
    states: torch.Tensor,
    actions: torch.Tensor,
    seq_length: int,
    out_dir: Path,
    source_image_size: int = 512,
    save_fp16: bool = True,
    save_visualization: bool = True,
    save_video: bool = True,
    select_mode: str = "manual",
    manual_density: str = "sparse",
    dense_agent_points: int = 10,
    dense_block_points: int = 20,
) -> dict[str, Any]:
    if states.ndim != 2:
        raise ValueError(f"write_single_episode expected states [T,D], got {tuple(states.shape)}")
    if actions.ndim != 2:
        raise ValueError(f"write_single_episode expected actions [T,A], got {tuple(actions.shape)}")
    points, visibility = pusht_state_to_points(
        states[:seq_length],
        select_mode=select_mode,
        manual_density=manual_density,
        dense_agent_points=dense_agent_points,
        dense_block_points=dense_block_points,
    )
    points = points[0]
    visibility = visibility[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(points.half() if save_fp16 else points, out_dir / "trace.pth")
    torch.save(visibility, out_dir / "visibility.pth")
    torch.save(actions[:seq_length].float().contiguous().clone(), out_dir / "actions.pth")
    torch.save(states[:seq_length].float().contiguous().clone(), out_dir / "states.pth")
    metadata = {
        "episode_id": episode_id,
        "seq_length": int(seq_length),
        "num_points": int(points.shape[-2]),
        "select_mode": select_mode,
        "manual_density": manual_density,
        "dense_agent_points": int(dense_agent_points),
        "dense_block_points": int(dense_block_points),
        "point_order": point_schema(select_mode, manual_density, dense_agent_points, dense_block_points)[0],
        "entity_ids": point_schema(select_mode, manual_density, dense_agent_points, dense_block_points)[1],
        "coord_frame": f"2D simulator/image coordinates, nominal {source_image_size}x{source_image_size}",
        "video_path": str(video_path) if video_path is not None else None,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    if save_visualization:
        from .viz import save_selected_keypoints, save_trace_overlay, save_trace_video

        frames: list[np.ndarray] = []
        fps = 15.0
        if video_path is not None and video_path.exists():
            frames, fps = read_rgb_frames(video_path, max_frames=int(seq_length))
        first_rgb = frames[0] if frames else None
        last_rgb = frames[min(len(frames), int(seq_length)) - 1] if frames else None
        viz_dir = out_dir / "visualizations"
        save_selected_keypoints(
            points.float()[0],
            viz_dir / "01_selected_keypoints.png",
            rgb=first_rgb,
            source_image_size=source_image_size,
            title=f"{episode_id} selected keypoints (frame 0)",
        )
        if save_video:
            save_trace_video(
                points.float(),
                viz_dir / "02_tracks_2d.mp4",
                frames=frames,
                source_image_size=source_image_size,
                fps=fps,
            )
        save_trace_overlay(
            points.float(),
            viz_dir / "02_tracks_2d_final.png",
            rgb=last_rgb,
            source_image_size=source_image_size,
            title=f"{episode_id} 2D trace (final frame)",
        )
    return metadata
