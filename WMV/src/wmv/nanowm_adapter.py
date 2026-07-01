from __future__ import annotations

from collections.abc import Callable
from typing import Any


class NanoWMVerifierAdapter:
    """Thin adapter around NanoWM's `rollout(obs_0, act)` planning contract."""

    def __init__(self, world_model: Any, decode_rollout: Callable[[dict], object] | None = None):
        self.world_model = world_model
        self.decode_rollout = decode_rollout or (lambda latent: latent)

    def predict(self, observation: dict, actions: object) -> object:
        latent_rollout, _ = self.world_model.rollout(obs_0=observation, act=actions)
        return self.decode_rollout(latent_rollout)


def make_cem_objective(score_candidates: Callable[[object], object]) -> Callable:
    """Convert verifier scores (higher is better) into NanoWM CEM losses."""

    def objective(z_obses: object, _goal: object) -> object:
        return 1.0 - score_candidates(z_obses)

    return objective

