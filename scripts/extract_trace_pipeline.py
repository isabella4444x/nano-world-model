"""Semantic keypoint selection, 2D tracking, and 3D lifting for extract_trace.ipynb.

Selection intentionally matches mu0's preprocessing: GroundingDINO -> SAM2
semantic masks -> uniform sampling from their union. DINOv2 is not used here:
in mu0 it belongs to the policy feature encoder, which is out of scope.
Tracking and lifting reuse MolmoMotion's AllTracker and ViPE scripts.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class TraceConfig:
    video_path: str
    object_classes: tuple[str, ...]
    work_dir: str
    geometry_dir: str = ""  # TraceExtract episode with depth.npy + cameras.npz
    keyframes: tuple[int, ...] = ()
    keyframe_stride: int = 30
    num_keyframes: int = 5
    num_keypoints: int = 32
    seed: int = 0
    top_k_masks: int = 8
    max_side: int = 512
    depth_step: int = 1
    device: str = "cuda"
    mu0_root: str = "/root/mu0"
    molmotion_root: str = "/root/molmo-motion/data_generation"
    gdino_config: str = "/root/WMV/ckpts/GroundingDINO_SwinT_OGC_local.py"
    gdino_ckpt: str = "/root/WMV/ckpts/groundingdino_swint_ogc.pth"
    sam_ckpt: str = "/root/WMV/ckpts/sam2.1_hiera_large.pt"
    sam_model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml"
    box_threshold: float = 0.30
    text_threshold: float = 0.25
    box_threshold_pass2: float = 0.15
    text_threshold_pass2: float = 0.15
    alltracker_ckpt: str = "/root/WMV/ckpts/alltracker.pth"

    @property
    def video(self) -> Path:
        return Path(self.video_path).expanduser().resolve()

    @property
    def work(self) -> Path:
        return Path(self.work_dir).expanduser().resolve()

    @property
    def video_id(self) -> str:
        return self.video.stem


def _run(cmd: Sequence[str], *, cwd: str | Path | None = None) -> None:
    print("$", " ".join(map(str, cmd)))
    subprocess.run(list(map(str, cmd)), cwd=cwd, check=True, env=os.environ.copy())


def prepare(cfg: TraceConfig) -> dict[str, Path]:
    if not cfg.video.is_file() or cfg.video.suffix.lower() != ".mp4":
        raise FileNotFoundError(f"Expected an .mp4 video: {cfg.video}")
    paths = {
        "root": cfg.work,
        "query": cfg.work / "query_points",
        "tracks2d": cfg.work / "tracks_2d",
        "vipe": cfg.work / "vipe_results",
        "tracks3d": cfg.work / "tracks_3d",
        "debug": cfg.work / "debug",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    (cfg.work / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    return paths


def video_info(video: Path) -> tuple[int, int, int, float]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open {video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    return n, h, w, fps


def choose_keyframes(cfg: TraceConfig) -> list[int]:
    n, _, _, _ = video_info(cfg.video)
    if cfg.keyframes:
        inds = sorted(set(int(i) for i in cfg.keyframes))
    elif cfg.keyframe_stride > 0:
        inds = list(range(0, n, cfg.keyframe_stride))
        if cfg.num_keyframes > 0 and len(inds) > cfg.num_keyframes:
            take = np.linspace(0, len(inds) - 1, cfg.num_keyframes).round().astype(int)
            inds = [inds[i] for i in take]
    else:
        inds = np.linspace(0, n - 1, cfg.num_keyframes).round().astype(int).tolist()
    if not inds or min(inds) < 0 or max(inds) >= n:
        raise ValueError(f"Invalid keyframes {inds}; video has {n} frames")
    # MolmoMotion's AllTracker runs a forward pass from every query frame.
    # For non-zero query frames it expects at least a two-frame tail, so a
    # query at the final video frame fails with `assert T == 2`.  Keep frame 0
    # unchanged, but clamp any later query to n-2.  This makes explicit
    # notebook keyframes robust when swapping to short videos.
    if n > 1:
        last_safe = n - 2
        fixed = [0 if i == 0 else min(i, last_safe) for i in inds]
        fixed = sorted(set(fixed))
        if fixed != inds:
            print(
                f"Adjusted keyframes for AllTracker: {inds} -> {fixed} "
                f"(video has {n} frames; nonzero query frames need >=2-frame tail)"
            )
        inds = fixed
    return inds


def read_frames(video: Path, indices: Iterable[int]) -> dict[int, np.ndarray]:
    wanted = sorted(set(indices))
    cap = cv2.VideoCapture(str(video))
    out: dict[int, np.ndarray] = {}
    for idx in wanted:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"Failed to decode frame {idx}")
        out[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cap.release()
    return out


def show_frames(frames: dict[int, np.ndarray], cols: int = 3) -> None:
    rows = int(np.ceil(len(frames) / cols))
    _, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (idx, image) in zip(axes.ravel(), frames.items()):
        ax.imshow(image); ax.set_title(f"frame {idx}"); ax.axis("off")
    plt.tight_layout()


def load_segmenter(cfg: TraceConfig):
    mu0_src = str(Path(cfg.mu0_root) / "src")
    if mu0_src not in sys.path:
        sys.path.insert(0, mu0_src)
    from lerobot.inference_helpers.grounded_sam import GroundedHandSegmenter
    # mu0's wrapper eagerly asks NLTK to download four corpora even though this
    # GroundingDINO inference path does not use NLTK. Offline nodes can hang for
    # minutes there, so make the best-effort prefetch a no-op for this notebook.
    try:
        import nltk
        nltk.download = lambda *args, **kwargs: False
    except ImportError:
        pass
    for path in (cfg.gdino_config, cfg.gdino_ckpt, cfg.sam_ckpt):
        if not Path(path).exists():
            raise FileNotFoundError(path)
    return GroundedHandSegmenter(
        gdino_config=cfg.gdino_config,
        gdino_checkpoint=cfg.gdino_ckpt,
        sam_checkpoint=cfg.sam_ckpt,
        sam_model_cfg=cfg.sam_model_cfg,
        device=cfg.device,
        box_threshold=cfg.box_threshold,
        text_threshold=cfg.text_threshold,
        box_threshold_pass2=cfg.box_threshold_pass2,
        text_threshold_pass2=cfg.text_threshold_pass2,
    )


def sample_mask_union(masks: Sequence[np.ndarray], k: int, rng: np.random.Generator) -> np.ndarray:
    """Return (K,2) xy pixels; identical sampling policy to mu0 helper."""
    if not masks:
        raise RuntimeError("No semantic masks found; adjust classes/thresholds")
    h, w = masks[0].shape
    union = np.zeros((h, w), dtype=bool)
    for mask in masks:
        if mask.shape != (h, w):
            raise ValueError("Mask shape mismatch")
        union |= mask.astype(bool)
    flat = np.flatnonzero(union)
    if flat.size == 0:
        raise RuntimeError("Semantic mask union is empty")
    chosen = rng.choice(flat, size=k, replace=flat.size < k)
    y, x = np.divmod(chosen, w)
    return np.stack([x, y], axis=-1).astype(np.int32)


def select_semantic_keypoints(cfg: TraceConfig, frames: dict[int, np.ndarray], segmenter) -> dict[int, dict]:
    paths = prepare(cfg)
    rng = np.random.default_rng(cfg.seed)
    result: dict[int, dict] = {}
    for frame_idx, image in frames.items():
        segs = segmenter.segment_with_classes(
            image, classes=list(cfg.object_classes), top_k=cfg.top_k_masks
        )
        masks = [s.mask for s in segs]
        xy = sample_mask_union(masks, cfg.num_keypoints, rng)
        h, w = image.shape[:2]
        query = np.column_stack([np.full(len(xy), frame_idx), xy]).astype(np.int32)
        qpath = paths["query"] / f"{cfg.video_id}_f{frame_idx}.npz"
        np.savez_compressed(qpath, query_points=query, dim=np.array([h, w], np.int32))
        result[frame_idx] = {"xy": xy, "segmentations": segs, "path": qpath}
        overlay = image.copy()
        union = np.logical_or.reduce(masks)
        overlay[union] = (0.55 * overlay[union] + 0.45 * np.array([30, 220, 80])).astype(np.uint8)
        for x, y in xy:
            cv2.circle(overlay, (int(x), int(y)), 4, (255, 30, 30), -1)
        cv2.imwrite(str(paths["debug"] / f"selected_f{frame_idx}.jpg"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        print(f"frame {frame_idx}: {len(segs)} masks -> {len(xy)} points -> {qpath}")
    return result


def show_selection(cfg: TraceConfig, selected: dict[int, dict], frames: dict[int, np.ndarray]) -> None:
    vis = {}
    for idx, item in selected.items():
        image = frames[idx].copy()
        masks = [s.mask for s in item["segmentations"]]
        union = np.logical_or.reduce(masks)
        image[union] = (0.55 * image[union] + 0.45 * np.array([30, 220, 80])).astype(np.uint8)
        for x, y in item["xy"]:
            cv2.circle(image, (int(x), int(y)), 4, (255, 30, 30), -1)
        vis[idx] = image
    show_frames(vis)
    out = prepare(cfg)["root"] / "visualizations"
    out.mkdir(parents=True, exist_ok=True)
    cols, rows = min(3, len(vis)), int(np.ceil(len(vis) / min(3, len(vis))))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)
    for ax in axes.ravel(): ax.axis("off")
    for ax, (idx, image) in zip(axes.ravel(), vis.items()):
        ax.imshow(image); ax.set_title(f"semantic selection — frame {idx}")
    fig.tight_layout(); fig.savefig(out / "01_selected_keypoints.png", dpi=160)
    plt.close(fig)


def run_alltracker(cfg: TraceConfig, selected: dict[int, dict], force: bool = False) -> Path:
    paths = prepare(cfg)
    tracker = Path(cfg.molmotion_root) / "third_party/alltracker"
    script = tracker / "run-query-points.py"
    per_frame = []
    for frame_idx, item in selected.items():
        clip = f"{cfg.video_id}_f{frame_idx}"
        out = paths["tracks2d"] / cfg.video_id / f"{clip}.npz"
        if force and out.exists(): out.unlink()
        if not out.exists():
            cmd = [sys.executable, str(script), "--file", cfg.video_id, "--clip", clip,
                   "--video_path", str(cfg.video), "--query_path", str(item["path"]),
                   "--out_root", str(paths["tracks2d"]), "--max_frames", "0",
                   "--max_side", str(cfg.max_side)]
            if cfg.alltracker_ckpt: cmd += ["--ckpt_init", cfg.alltracker_ckpt]
            _run(cmd, cwd=tracker)
        per_frame.append(out)
    merged = paths["tracks2d"] / cfg.video_id / f"{cfg.video_id}_merged.npz"
    arrays = [np.load(p) for p in per_frame]
    np.savez_compressed(merged,
        tracks=np.concatenate([a["tracks"] for a in arrays], axis=1),
        visibility=np.concatenate([a["visibility"] for a in arrays], axis=1),
        dim=arrays[0]["dim"])
    print("merged 2D tracks:", merged)
    return merged


def run_vipe(cfg: TraceConfig, force: bool = False) -> Path:
    paths = prepare(cfg)
    rgb_out = paths["vipe"] / "rgb" / cfg.video.name
    if force and paths["vipe"].exists():
        shutil.rmtree(paths["vipe"]); paths["vipe"].mkdir(parents=True)
    if not rgb_out.exists():
        _run(["vipe", "infer", str(cfg.video), "--output", str(paths["vipe"])])
    return paths["vipe"]


def lift_tracks_3d(cfg: TraceConfig, tracks2d: Path, force: bool = False) -> Path:
    paths = prepare(cfg)
    script = Path(cfg.molmotion_root) / "third_party/vipe/scripts/vipe_to_colmap_general.py"
    sequence = f"{cfg.video_id}_merged"
    expected = paths["tracks3d"] / "trace" / f"{sequence}_3d_tracks.npz"
    if force and expected.exists(): expected.unlink()
    if not expected.exists():
        _run([sys.executable, str(script), str(paths["vipe"]), "--sequence", sequence,
              "--video_stem", cfg.video_id, "--track_path", str(tracks2d),
              "--depth_step", str(cfg.depth_step), "--dataset_tag", "trace",
              "--output", str(paths["tracks3d"])])
    if not expected.exists():
        raise FileNotFoundError(f"Lift script did not create {expected}")
    return expected


def lift_tracks_3d_provided(cfg: TraceConfig, tracks2d: Path, force: bool = False) -> Path:
    """Lift AllTracker pixels with TraceExtract depth/intrinsics/extrinsics.

    `cameras.npz["extrinsics"]` is treated as camera-to-world, matching
    TraceExtract and the near-identity first pose in the released mu0 data.
    Tracks are scaled if the MP4 and depth resolutions differ.
    """
    if not cfg.geometry_dir:
        raise ValueError("geometry_dir is required for provided geometry")
    episode = Path(cfg.geometry_dir).expanduser().resolve()
    depth_path, camera_path = episode / "depth.npy", episode / "cameras.npz"
    if not depth_path.exists() or not camera_path.exists():
        raise FileNotFoundError(f"Need {depth_path} and {camera_path}")

    paths = prepare(cfg)
    expected = paths["tracks3d"] / "provided" / f"{cfg.video_id}_3d_tracks.npz"
    expected.parent.mkdir(parents=True, exist_ok=True)
    if expected.exists() and not force:
        return expected

    d2 = np.load(tracks2d)
    tracks = np.asarray(d2["tracks"], dtype=np.float32)  # T,N,2
    visible_2d = np.asarray(d2["visibility"], dtype=bool)
    track_h, track_w = map(int, d2["dim"])
    depth = np.load(depth_path, mmap_mode="r")
    cameras = np.load(camera_path)
    intrinsics = np.asarray(cameras["intrinsics"], dtype=np.float32)
    c2w = np.asarray(cameras["extrinsics"], dtype=np.float32)

    t_count = min(len(tracks), len(depth), len(intrinsics), len(c2w))
    if t_count == 0:
        raise ValueError("No overlapping frames between tracks and geometry")
    if len(tracks) != len(depth):
        print(f"WARNING: tracks T={len(tracks)}, geometry T={len(depth)}; using T={t_count}")
    depth_h, depth_w = depth.shape[1:3]
    sx, sy = depth_w / track_w, depth_h / track_h
    n_points = tracks.shape[1]
    xyz = np.full((n_points, t_count, 3), np.nan, dtype=np.float32)
    visible_3d = np.zeros((n_points, t_count, 1), dtype=bool)

    for t in range(t_count):
        valid = visible_2d[t].copy()
        xy = tracks[t].copy()
        x = np.rint(xy[:, 0] * sx).astype(np.int64)
        y = np.rint(xy[:, 1] * sy).astype(np.int64)
        valid &= (x >= 0) & (x < depth_w) & (y >= 0) & (y < depth_h)
        ids = np.flatnonzero(valid)
        if not len(ids):
            continue
        z = np.asarray(depth[t, y[ids], x[ids]], dtype=np.float32)
        good = np.isfinite(z) & (z > 1e-4)
        ids, z = ids[good], z[good]
        if not len(ids):
            continue
        px, py = x[ids].astype(np.float32), y[ids].astype(np.float32)
        k = intrinsics[t]
        cam = np.stack([(px - k[0, 2]) / k[0, 0] * z,
                        (py - k[1, 2]) / k[1, 1] * z, z], axis=-1)
        world = cam @ c2w[t, :3, :3].T + c2w[t, :3, 3]
        xyz[ids, t] = world
        visible_3d[ids, t, 0] = True

    np.savez_compressed(expected, points_3d=xyz, visibility=visible_3d,
                        tracks_2d=tracks[:t_count], frame_count=t_count,
                        geometry_dir=str(episode))
    print(f"provided-geometry 3D tracks: {expected}; valid={visible_3d.mean():.3f}")
    return expected


def summarize_outputs(tracks2d: Path, tracks3d: Path) -> None:
    d2 = np.load(tracks2d); d3 = np.load(tracks3d)
    print("2D:", {k: d2[k].shape for k in d2.files})
    print("3D:", {k: d3[k].shape for k in d3.files})
    if "visibility" in d3:
        print("3D valid ratio:", float(d3["visibility"].mean()))


def visualize_2d_tracks(cfg: TraceConfig, tracks2d: Path) -> tuple[Path, Path]:
    """Save a progressive 2D trajectory overlay MP4 and final-frame PNG."""
    paths = prepare(cfg); out = paths["root"] / "visualizations"; out.mkdir(exist_ok=True)
    d = np.load(tracks2d); tracks = d["tracks"]; vis = d["visibility"].astype(bool)
    frames = read_frames(cfg.video, range(min(len(tracks), video_info(cfg.video)[0])))
    n = tracks.shape[1]
    colors = (plt.get_cmap("hsv")(np.linspace(0, 1, n, endpoint=False))[:, :3] * 255).astype(np.uint8)
    h, w = next(iter(frames.values())).shape[:2]
    mp4 = out / "02_tracks_2d.mp4"; png = out / "02_tracks_2d_final.png"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), max(video_info(cfg.video)[3], 1), (w, h))
    last = None
    for t, rgb in frames.items():
        canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for j in range(n):
            color = tuple(int(x) for x in colors[j][::-1])
            valid_ts = np.flatnonzero(vis[:t + 1, j])
            if len(valid_ts) > 1:
                pts = np.rint(tracks[valid_ts, j]).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [pts], False, color, 1, cv2.LINE_AA)
            if vis[t, j]:
                x, y = np.rint(tracks[t, j]).astype(int); cv2.circle(canvas, (x, y), 3, color, -1)
        cv2.putText(canvas, f"frame {t}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 2)
        writer.write(canvas); last = canvas
    writer.release(); cv2.imwrite(str(png), last)
    print("2D visualization:", mp4, png); return mp4, png


def visualize_geometry(cfg: TraceConfig) -> Path:
    """Save RGB/depth/camera-center diagnostic for the provided geometry."""
    episode = Path(cfg.geometry_dir); images = np.load(episode / "images.npy", mmap_mode="r")
    depth = np.load(episode / "depth.npy", mmap_mode="r"); cams = np.load(episode / "cameras.npz")
    out = prepare(cfg)["root"] / "visualizations"; out.mkdir(exist_ok=True)
    ids = [0, len(images)//2, len(images)-1]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    lo, hi = np.nanpercentile(depth, [2, 98])
    for col, t in enumerate(ids):
        axes[0,col].imshow(images[t]); axes[0,col].set_title(f"RGB frame {t}"); axes[0,col].axis("off")
        axes[1,col].imshow(depth[t], cmap="turbo", vmin=lo, vmax=hi); axes[1,col].set_title(f"metric depth {t}"); axes[1,col].axis("off")
    fig.suptitle(f"K[0]={np.array2string(cams['intrinsics'][0], precision=1)}")
    fig.tight_layout(); path = out / "03_geometry_rgb_depth.png"; fig.savefig(path, dpi=150); plt.close(fig)
    print("geometry visualization:", path); return path


def visualize_3d_tracks(cfg: TraceConfig, tracks3d: Path) -> tuple[Path, Path]:
    """Save full 3D traces as a PNG and a rotating-view MP4."""
    d = np.load(tracks3d); xyz = d["points_3d"]; vis = d["visibility"][..., 0].astype(bool)
    out = prepare(cfg)["root"] / "visualizations"; out.mkdir(exist_ok=True)
    colors = plt.get_cmap("hsv")(np.linspace(0, 1, len(xyz), endpoint=False))[:, :3]
    valid_xyz = xyz[vis]
    center = np.nanmedian(valid_xyz, axis=0); span = max(float(np.nanpercentile(np.abs(valid_xyz-center), 98)), .02)
    def draw(azim: float):
        fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(111, projection="3d")
        for j in range(len(xyz)):
            # Never bridge occlusion gaps or depth failures with a long line.
            # A 15 cm/frame jump is also treated as a depth/tracker discontinuity.
            good = vis[j].copy()
            step = np.linalg.norm(np.diff(xyz[j], axis=0), axis=1)
            edge = good[:-1] & good[1:] & np.isfinite(step) & (step < 0.15)
            for t in np.flatnonzero(edge):
                p = xyz[j, t:t+2]
                ax.plot(p[:,0], p[:,1], p[:,2], color=colors[j], linewidth=1.2)
            if np.any(good):
                p = xyz[j, good]; ax.scatter(p[:,0], p[:,1], p[:,2], color=colors[j], s=2)
        ax.set(xlim=(center[0]-span,center[0]+span), ylim=(center[1]-span,center[1]+span), zlim=(center[2]-span,center[2]+span))
        ax.set_xlabel("world X (m)"); ax.set_ylabel("world Y (m)"); ax.set_zlabel("world Z (m)"); ax.view_init(25, azim)
        ax.set_title(f"3D semantic point traces — valid {vis.mean():.1%}"); fig.tight_layout(); return fig
    png = out / "04_tracks_3d.png"; fig = draw(45); fig.savefig(png, dpi=170); plt.close(fig)
    mp4 = out / "04_tracks_3d_rotate.mp4"; writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 18, (800,700))
    for azim in np.linspace(0, 360, 72, endpoint=False):
        fig = draw(float(azim)); fig.canvas.draw(); rgba = np.asarray(fig.canvas.buffer_rgba()); frame = cv2.cvtColor(rgba[:,:,:3], cv2.COLOR_RGB2BGR)
        writer.write(cv2.resize(frame, (800,700))); plt.close(fig)
    writer.release(); print("3D visualization:", png, mp4); return png, mp4
