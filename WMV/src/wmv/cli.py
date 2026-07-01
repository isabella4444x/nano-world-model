from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .keypoints import ManualKeypointSelector
from .schemas import Keypoint, TraceBundle
from .dino import DinoV2PatchEncoder
from .trace_extraction import SemanticKeypointExtractor
from .trajectory import camera_tracks_to_reference, lift_pixels_to_camera, trace_motion_features


def _write_keypoints(path: str, points: list[Keypoint]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([
        {"xy": list(point.xy), "entity_id": point.entity_id, "frame_index": point.frame_index}
        for point in points
    ], indent=2))


def _read_keypoints(path: str) -> list[Keypoint]:
    return [
        Keypoint(tuple(item["xy"]), int(item["entity_id"]), int(item.get("frame_index", 0)))
        for item in json.loads(Path(path).read_text())
    ]


def _save_trace(path: str, trace: TraceBundle) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        xyz=trace.xyz,
        visible=trace.visible,
        entity_ids=trace.entity_ids,
        keypoints_xy=np.asarray([point.xy for point in trace.keypoints]),
        keypoints_frame=np.asarray([point.frame_index for point in trace.keypoints]),
        caption=np.asarray(trace.caption or ""),
    )


def _load_trace(path: str) -> TraceBundle:
    data = np.load(path, allow_pickle=False)
    entities = data["entity_ids"]
    points = [
        Keypoint(tuple(xy), int(entity), int(frame))
        for xy, entity, frame in zip(data["keypoints_xy"], entities, data["keypoints_frame"])
    ]
    caption = str(data["caption"].item()) if "caption" in data else None
    return TraceBundle(data["xyz"], data["visible"], points, entities, caption)


def select_manual(args: argparse.Namespace) -> None:
    xy = [tuple(map(float, item.split(","))) for item in args.point]
    entities = args.entity if args.entity else None
    points = ManualKeypointSelector(xy, entities, args.frame_index).select([])
    _write_keypoints(args.output, points)
    print(f"wrote {len(points)} keypoints -> {args.output}")


def select_dino(args: argparse.Namespace) -> None:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("DINO selection requires `pip install -e '.[dino]'`") from exc
    images = [Image.open(path).convert("RGB") for path in args.image]
    patches = DinoV2PatchEncoder(args.model, args.device).encode(images)
    points = SemanticKeypointExtractor(
        num_entities=args.num_entities,
        keypoint_budget=args.budget,
        min_per_entity=args.min_per_entity,
        seed=args.seed,
    ).extract(patches)
    _write_keypoints(args.output, points)
    print(f"wrote {len(points)} DINO keypoints -> {args.output}")


def build_trace(args: argparse.Namespace) -> None:
    points = _read_keypoints(args.keypoints)
    data = np.load(args.tracking_npz, allow_pickle=False)
    uv = data["points_uv"]
    if len(points) != uv.shape[0]:
        raise ValueError(f"keypoint/track count mismatch: {len(points)} != {uv.shape[0]}")
    xyz_camera = lift_pixels_to_camera(uv, data["depth"], data["intrinsics"])
    xyz = camera_tracks_to_reference(xyz_camera, data["camera_to_world"], args.reference_index)
    visible = data["visible"].astype(bool) if "visible" in data else np.ones(xyz.shape[:2], bool)
    entities = np.asarray([point.entity_id for point in points])
    _save_trace(args.output, TraceBundle(xyz, visible, points, entities, args.caption))
    print(f"wrote trace {xyz.shape} -> {args.output}")


def prepare_training(args: argparse.Namespace) -> None:
    trace = _load_trace(args.trace)
    h = args.history_steps
    if not 0 < h < trace.xyz.shape[1]:
        raise ValueError("history_steps must leave non-empty history and future")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        history_xyz=trace.xyz[:, :h],
        future_xyz=trace.xyz[:, h:],
        history_visible=trace.visible[:, :h],
        future_visible=trace.visible[:, h:],
        keypoints_xy=np.asarray([point.xy for point in trace.keypoints]),
        entity_ids=trace.entity_ids,
        instruction=np.asarray(args.instruction),
    )
    print(f"wrote trace-WM sample P={trace.xyz.shape[0]} H={h} F={trace.xyz.shape[1]-h} -> {args.output}")


def score_traces(args: argparse.Namespace) -> None:
    target = _load_trace(args.target)
    prediction = _load_trace(args.prediction)
    target_features = trace_motion_features(target.xyz, target.visible)
    pred_features = trace_motion_features(prediction.xyz, prediction.visible)
    if target_features.shape != pred_features.shape:
        raise ValueError(f"feature shape mismatch: {target_features.shape} != {pred_features.shape}")
    mse = float(np.mean((target_features - pred_features) ** 2))
    score = float(np.exp(-mse / max(args.scale**2, 1e-12)))
    print(json.dumps({"trace_feature_mse": mse, "trace_score": score}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wmv")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("select-manual", help="Stage 1: write manual keypoints")
    p.add_argument("--point", action="append", required=True, help="pixel x,y; repeat per point")
    p.add_argument("--entity", action="append", type=int, help="entity id; repeat per point")
    p.add_argument("--frame-index", type=int, default=0)
    p.add_argument("--output", required=True)
    p.set_defaults(func=select_manual)

    p = sub.add_parser("select-dino", help="Stage 1: select entity-centric DINOv2 keypoints")
    p.add_argument("--image", action="append", required=True, help="representative frame; repeat as needed")
    p.add_argument("--model", default="facebook/dinov2-small")
    p.add_argument("--device", default="cpu")
    p.add_argument("--num-entities", type=int, default=8)
    p.add_argument("--budget", type=int, default=32)
    p.add_argument("--min-per-entity", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", required=True)
    p.set_defaults(func=select_dino)

    p = sub.add_parser("build-trace", help="Stage 2: lift tracked pixels into reference-frame 3D")
    p.add_argument("--keypoints", required=True)
    p.add_argument("--tracking-npz", required=True)
    p.add_argument("--reference-index", type=int, default=0)
    p.add_argument("--caption", default="")
    p.add_argument("--output", required=True)
    p.set_defaults(func=build_trace)

    p = sub.add_parser("prepare-training", help="Stage 3: split a trace-WM training example")
    p.add_argument("--trace", required=True)
    p.add_argument("--history-steps", type=int, required=True)
    p.add_argument("--instruction", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=prepare_training)

    p = sub.add_parser("score-traces", help="Stage 4: score predicted vs target trace motion")
    p.add_argument("--target", required=True)
    p.add_argument("--prediction", required=True)
    p.add_argument("--scale", type=float, default=0.1)
    p.set_defaults(func=score_traces)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
