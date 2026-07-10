from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch



def _scale_points(points: np.ndarray, rgb: np.ndarray | None, source_image_size: int):
    if rgb is None:
        return points.copy(), int(source_image_size), int(source_image_size)
    h, w = rgb.shape[:2]
    scale = np.array([w / float(source_image_size), h / float(source_image_size)], dtype=np.float32)
    return points * scale, w, h


def _infer_agent_count(num_points: int) -> int:
    # sparse manual: 1 agent + 3 T; dense PushT defaults: 3 agent + 6 T;
    # older dense debug: 10 agent + 20 T.
    if num_points == 9:
        return 3
    if num_points == 30:
        return 10
    return 1


def _entity_groups(num_points: int):
    agent_count = min(_infer_agent_count(num_points), num_points)
    return {
        "round ball / agent": {"indices": list(range(agent_count)), "color_rgb": (31, 119, 180)},
        "T block": {"indices": list(range(agent_count, num_points)), "color_rgb": (255, 127, 14)},
    }


def save_selected_keypoints(
    points: torch.Tensor,
    out_path: str | Path,
    rgb: np.ndarray | None = None,
    source_image_size: int = 512,
    title: str = "selected keypoints",
):
    """Save first-frame selected keypoints on a real RGB underlay."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pts = points.detach().cpu().float().numpy()
    if pts.ndim == 3:
        pts = pts[0]
    draw_pts, w, h = _scale_points(pts, rgb, source_image_size)

    fig, ax = plt.subplots(1, 1, figsize=(7, 7))
    if rgb is not None:
        ax.imshow(rgb)
    else:
        ax.set_facecolor("white")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)
    for label, spec in _entity_groups(draw_pts.shape[0]).items():
        color = np.array(spec["color_rgb"]) / 255.0
        idx = spec["indices"]
        if not idx:
            continue
        xy = draw_pts[idx]
        ax.scatter(xy[:, 0], xy[:, 1], color=color, s=42, edgecolors="white", linewidths=0.8, label=label)
        for point_id in idx:
            x, y = draw_pts[point_id]
            ax.text(x + 3, y + 3, str(point_id), color=color, fontsize=8, weight="bold")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.85)
    fig.tight_layout(pad=0)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def save_trace_video(
    points: torch.Tensor,
    out_path: str | Path,
    frames: list[np.ndarray] | None = None,
    source_image_size: int = 512,
    fps: float = 15.0,
):
    """Save a video with growing 2D trace lines on RGB frames."""
    import cv2

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pts = points.detach().cpu().float().numpy()
    t_len, num_points = pts.shape[:2]
    if frames is None or len(frames) == 0:
        frames = [np.ones((int(source_image_size), int(source_image_size), 3), dtype=np.uint8) * 255 for _ in range(t_len)]
    t_len = min(t_len, len(frames))
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps) if fps and fps > 0 else 15.0,
        (w, h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {out_path}")

    draw_pts, _, _ = _scale_points(pts[:t_len], frames[0], source_image_size)
    groups = _entity_groups(num_points)
    for t in range(t_len):
        canvas = frames[t].copy()
        for spec in groups.values():
            color_bgr = tuple(int(c) for c in spec["color_rgb"][::-1])
            for p in spec["indices"]:
                xy = draw_pts[: t + 1, p]
                xy = xy[np.isfinite(xy).all(axis=1)]
                if len(xy) >= 2:
                    cv2.polylines(canvas, [xy.astype(np.int32)], False, color_bgr, 2, lineType=cv2.LINE_AA)
                if len(xy) >= 1:
                    cv2.circle(canvas, tuple(xy[-1].astype(np.int32)), 4, color_bgr, -1, lineType=cv2.LINE_AA)
                    cv2.circle(canvas, tuple(xy[-1].astype(np.int32)), 5, (255, 255, 255), 1, lineType=cv2.LINE_AA)
        writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    writer.release()


def save_trace_overlay(
    points: torch.Tensor,
    out_path: str | Path,
    rgb: np.ndarray | None = None,
    source_image_size: int = 512,
    title: str = "2D trace",
):
    """Save RGB-underlay 2D trace visualization.

    Agent/pusher points use one color; all T-block points share another color.
    This matches the desired "tracks_2d_final" style: real image as the canvas,
    tracked keypoints drawn as short polylines.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pts = points.detach().cpu().float().numpy()  # [T,P,2] in 512-ish coords
    valid = np.isfinite(pts).all(axis=-1)
    if rgb is not None:
        h, w = rgb.shape[:2]
        scale = np.array([w / float(source_image_size), h / float(source_image_size)], dtype=np.float32)
        draw_pts = pts * scale
    else:
        h = w = int(source_image_size)
        draw_pts = pts

    fig, ax = plt.subplots(1, 1, figsize=(7, 7))
    if rgb is not None:
        ax.imshow(rgb)
    else:
        ax.set_facecolor("white")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)

    groups = _entity_groups(pts.shape[1])
    for label, spec in groups.items():
        color_rgb = np.array(spec["color_rgb"], dtype=np.float32) / 255.0
        for p in spec["indices"]:
            mask = valid[:, p]
            xy = draw_pts[mask, p]
            if len(xy) == 0:
                continue
            ax.plot(xy[:, 0], xy[:, 1], color=color_rgb, linewidth=1.8, alpha=0.88)
            ax.scatter(xy[-1:, 0], xy[-1:, 1], color=color_rgb, s=30, edgecolors="white", linewidths=0.7)
        ax.plot([], [], color=color_rgb, linewidth=2.5, label=label)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.85)
    fig.tight_layout(pad=0)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def save_prediction_plot(
    history: torch.Tensor,
    target: torch.Tensor,
    pred: torch.Tensor,
    out_path: str | Path,
    source_image_size: int = 512,
    target_mode: str = "delta",
):
    """Save a 2D trace plot for one sample."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    history = history.detach().cpu()
    target = target.detach().cpu()
    pred = pred.detach().cpu()
    current = history[-1]
    if target_mode == "delta":
        target_abs = current.unsqueeze(0) + target
        pred_abs = current.unsqueeze(0) + pred
    else:
        target_abs = target
        pred_abs = pred

    def unnorm(x):
        return (x + 1.0) * 0.5 * source_image_size

    hist_xy = unnorm(history)
    tgt_xy = unnorm(target_abs)
    pred_xy = unnorm(pred_abs)

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.set_xlim(0, source_image_size)
    ax.set_ylim(source_image_size, 0)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_title("2D trace forecast")
    for p in range(hist_xy.shape[1]):
        ax.plot(hist_xy[:, p, 0], hist_xy[:, p, 1], color="tab:gray", alpha=0.7)
        ax.plot(tgt_xy[:, p, 0], tgt_xy[:, p, 1], color="tab:green", alpha=0.8)
        ax.plot(pred_xy[:, p, 0], pred_xy[:, p, 1], color="tab:red", alpha=0.8, linestyle="--")
    ax.scatter(hist_xy[-1, :, 0], hist_xy[-1, :, 1], c="tab:blue", s=15, label="current")
    ax.legend(["history", "target", "pred", "current"], fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
