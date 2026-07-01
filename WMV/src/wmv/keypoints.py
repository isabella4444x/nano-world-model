from __future__ import annotations

from typing import Protocol, Sequence

from .schemas import Keypoint


class KeypointSelector(Protocol):
    """Stage A only: choose query points; never track or predict motion."""

    def select(self, frames: Sequence[object]) -> list[Keypoint]: ...


class ManualKeypointSelector:
    """Use user/simulator-provided points without changing downstream stages."""

    def __init__(
        self,
        points_xy: Sequence[Sequence[float]],
        entity_ids: Sequence[int] | None = None,
        frame_index: int = 0,
    ):
        self.points_xy = [tuple(map(float, point)) for point in points_xy]
        self.entity_ids = list(entity_ids) if entity_ids is not None else list(range(len(self.points_xy)))
        if len(self.entity_ids) != len(self.points_xy):
            raise ValueError("entity_ids and points_xy must have the same length")
        self.frame_index = frame_index

    def select(self, frames: Sequence[object]) -> list[Keypoint]:
        del frames
        return [
            Keypoint(xy=xy, entity_id=int(entity), frame_index=self.frame_index)
            for xy, entity in zip(self.points_xy, self.entity_ids)
        ]


class PrecomputedKeypointSelector:
    """Adapter for DINO/SAM/simulator selectors executed outside this process."""

    def __init__(self, keypoints: Sequence[Keypoint]):
        self.keypoints = list(keypoints)

    def select(self, frames: Sequence[object]) -> list[Keypoint]:
        del frames
        return list(self.keypoints)

