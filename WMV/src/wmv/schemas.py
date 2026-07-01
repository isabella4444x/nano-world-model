from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Keypoint:
    """A semantic query point in pixel coordinates."""

    xy: tuple[float, float]
    entity_id: int
    frame_index: int
    feature: np.ndarray | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Predicate:
    question: str
    desired_answer: str = "yes"
    weight: float = 1.0
    family: str = "semantic"


@dataclass
class TraceBundle:
    """TraceExtract/MolmoMotion-compatible trace container."""

    xyz: np.ndarray  # [P, T, 3], reference-camera metric coordinates
    visible: np.ndarray  # [P, T]
    keypoints: list[Keypoint]
    entity_ids: np.ndarray  # [P]
    caption: str | None = None


@dataclass
class VerificationResult:
    score: float
    accepted: bool
    abstained: bool = False
    components: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

