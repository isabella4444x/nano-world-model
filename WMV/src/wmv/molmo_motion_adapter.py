from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Sequence

import numpy as np

from .schemas import Keypoint, TraceBundle


class MolmoMotionAdapter:
    """Turn known WMV keypoints into MolmoMotion `[P,F,3]` predictions.

    The processor/model are injected so importing WMV does not require the
    4B MolmoMotion stack. `points_3d_history` follows the official quickstart's
    [H,P,3] convention and is returned as [P,H+F,3] in a TraceBundle.
    """

    def __init__(self, processor: Any, model: Any, device: str | None = None):
        self.processor = processor
        self.model = model
        self.device = device

    def predict(
        self,
        history_frames: Sequence[object],
        keypoints: Sequence[Keypoint],
        points_3d_history: Any,
        action: str,
        future_horizon: int,
    ) -> TraceBundle:
        try:
            import torch
        except ImportError as exc:
            raise ImportError("MolmoMotion inference requires torch") from exc
        points_2d = torch.as_tensor([point.xy for point in keypoints], dtype=torch.float32)
        history_3d = torch.as_tensor(points_3d_history, dtype=torch.float32)
        inputs = self.processor(
            history_frames=list(history_frames),
            points_2d_at_t0=points_2d,
            points_3d_history=history_3d,
            action=action,
            future_horizon=future_horizon,
        )
        if self.device is not None:
            inputs = {key: value.to(self.device) if torch.is_tensor(value) else value for key, value in inputs.items()}
        context = torch.inference_mode() if hasattr(torch, "inference_mode") else nullcontext()
        with context:
            output = self.model.predict_trajectory(**inputs)
        future = output.future_3d.detach().float().cpu().numpy()
        history = history_3d.detach().float().cpu().numpy().transpose(1, 0, 2)
        xyz = np.concatenate([history, future], axis=1)
        visible = np.ones(xyz.shape[:2], dtype=bool)
        entities = np.asarray([point.entity_id for point in keypoints], dtype=np.int64)
        return TraceBundle(xyz, visible, list(keypoints), entities, caption=action)

