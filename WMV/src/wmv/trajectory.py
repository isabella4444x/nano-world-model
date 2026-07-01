from __future__ import annotations

import numpy as np


def lift_pixels_to_camera(points_uv: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """Lift tracked pixels into metric camera coordinates.

    Args:
        points_uv: [P,T,2] pixel coordinates.
        depth: [P,T] metric depth sampled at those coordinates.
        intrinsics: [3,3] or [T,3,3] camera intrinsics.
    """
    uv = np.asarray(points_uv, dtype=float)
    z = np.asarray(depth, dtype=float)
    k = np.asarray(intrinsics, dtype=float)
    if uv.shape[:-1] != z.shape or uv.shape[-1] != 2:
        raise ValueError(f"Expected uv [P,T,2] and depth [P,T], got {uv.shape}, {z.shape}")
    if k.ndim == 2:
        k = np.broadcast_to(k, (uv.shape[1], 3, 3))
    fx, fy = k[:, 0, 0][None], k[:, 1, 1][None]
    cx, cy = k[:, 0, 2][None], k[:, 1, 2][None]
    x = (uv[..., 0] - cx) / fx * z
    y = (uv[..., 1] - cy) / fy * z
    return np.stack([x, y, z], axis=-1)


def camera_tracks_to_reference(
    xyz_camera: np.ndarray,
    camera_to_world: np.ndarray,
    reference_index: int = 0,
) -> np.ndarray:
    """Transform per-frame camera tracks into the reference camera frame.

    This is the common geometry behind MolmoMotion's ViPE lifting and μ0's
    globally aligned reconstruction. `camera_to_world` is [T,4,4].
    """
    xyz = np.asarray(xyz_camera, dtype=float)
    poses = np.asarray(camera_to_world, dtype=float)
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or poses.shape != (xyz.shape[1], 4, 4):
        raise ValueError(f"Shape mismatch: xyz={xyz.shape}, poses={poses.shape}")
    homogeneous = np.concatenate([xyz, np.ones((*xyz.shape[:2], 1))], axis=-1)
    world = np.einsum("tij,ptj->pti", poses, homogeneous)
    world_to_reference = np.linalg.inv(poses[reference_index])
    reference = np.einsum("ij,ptj->pti", world_to_reference, world)
    return reference[..., :3]


def anchor_relative(traces_xyz: np.ndarray, point_index: int = 0, time_index: int = 0) -> np.ndarray:
    """MolmoMotion-style metric coordinates relative to one query anchor."""
    traces = np.asarray(traces_xyz, dtype=float)
    return traces - traces[point_index, time_index]


def trace_motion_features(traces_xyz: np.ndarray, visible: np.ndarray | None = None) -> np.ndarray:
    """Compact action-relevant features for a sparse trace IDM.

    Returns per-point start/end displacement, mean velocity, path length and
    final distance to the point-set centroid. This intentionally discards
    appearance/background dimensions retained by a dense world-model latent.
    """
    traces = np.asarray(traces_xyz, dtype=float)
    if visible is None:
        visible = np.ones(traces.shape[:2], dtype=bool)
    out = []
    for point in range(traces.shape[0]):
        valid = traces[point, visible[point]]
        if len(valid) < 2:
            out.append(np.zeros(8, dtype=float))
            continue
        delta = valid[-1] - valid[0]
        velocity = np.diff(valid, axis=0).mean(axis=0)
        path_length = np.linalg.norm(np.diff(valid, axis=0), axis=-1).sum()
        final_radius = np.linalg.norm(valid[-1] - traces[:, -1].mean(axis=0))
        out.append(np.concatenate([delta, velocity, [path_length, final_radius]]))
    return np.asarray(out)

