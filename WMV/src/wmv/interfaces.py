from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import numpy as np

from .schemas import Keypoint, TraceBundle


class TraceExtractor(Protocol):
    """Stage B: track/lift an arbitrary query set into a TraceBundle."""

    def extract(self, frames: Sequence[object], keypoints: Sequence[Keypoint]) -> TraceBundle: ...


@dataclass
class TraceTrainingExample:
    """Selector-agnostic supervision consumed by a trace world model."""

    observation: Any
    instruction: str
    keypoints: list[Keypoint]
    history_xyz: np.ndarray  # [P,H,3]
    future_xyz: np.ndarray  # [P,F,3]
    history_visible: np.ndarray
    future_visible: np.ndarray


def split_trace_example(
    observation: Any,
    instruction: str,
    trace: TraceBundle,
    history_steps: int,
) -> TraceTrainingExample:
    if not 0 < history_steps < trace.xyz.shape[1]:
        raise ValueError("history_steps must split the trace into non-empty history/future")
    return TraceTrainingExample(
        observation=observation,
        instruction=instruction,
        keypoints=list(trace.keypoints),
        history_xyz=trace.xyz[:, :history_steps],
        future_xyz=trace.xyz[:, history_steps:],
        history_visible=trace.visible[:, :history_steps],
        future_visible=trace.visible[:, history_steps:],
    )


class TraceWorldModel(Protocol):
    """Stage C: predict future traces; selector provenance is intentionally absent."""

    def predict_trace(self, example: TraceTrainingExample) -> TraceBundle: ...


class ActionExpert(Protocol):
    """Stage D: map trace intent/features plus embodiment state to actions."""

    def predict_action(self, trace: TraceBundle, robot_observation: Any, instruction: str) -> Any: ...

