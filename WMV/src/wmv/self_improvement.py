from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .schemas import VerificationResult


class SubgoalGenerator(Protocol):
    def propose(self, observation: Any, task: str, count: int) -> list[Any]: ...


@dataclass
class CycleCandidate:
    subgoal: Any
    action: Any
    rollout: Any
    verification: VerificationResult
    acquisition_value: float


class VerificationCycle:
    """WAV cycle with pluggable semantic/trace consistency and active querying."""

    def __init__(self, subgoals: SubgoalGenerator, inverse_model: Any, world_model: Any, verify: Any):
        self.subgoals = subgoals
        self.inverse_model = inverse_model
        self.world_model = world_model
        self.verify = verify

    def discover(self, observation: Any, task: str, count: int = 8) -> list[CycleCandidate]:
        candidates = []
        for subgoal in self.subgoals.propose(observation, task, count):
            action = self.inverse_model.infer(observation, subgoal)
            rollout = self.world_model.predict(observation, action)
            result = self.verify(observation, subgoal, action, rollout)
            disagreement = 1.0 - result.score
            decision_proximity = 1.0 - abs(result.score - 0.5) * 2.0
            value = disagreement * max(decision_proximity, 0.0)
            candidates.append(CycleCandidate(subgoal, action, rollout, result, value))
        return sorted(candidates, key=lambda item: item.acquisition_value, reverse=True)

