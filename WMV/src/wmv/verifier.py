from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .schemas import Predicate, TraceBundle, VerificationResult


class SemanticPredicateVerifier:
    """Scores SWM-style future questions using desired-answer probabilities."""

    def __init__(self, answer_probability: Callable[[object, object, str, str], float]):
        self.answer_probability = answer_probability

    def verify(self, observation: object, actions: object, predicates: Sequence[Predicate]) -> VerificationResult:
        scores = [
            float(self.answer_probability(observation, actions, item.question, item.desired_answer))
            for item in predicates
        ]
        weights = np.asarray([item.weight for item in predicates], dtype=float)
        score = float(np.average(scores, weights=weights)) if scores else 1.0
        return VerificationResult(score, score >= 0.5, components={"semantic": score}, diagnostics={"predicates": scores})


class TraceReachabilityVerifier:
    """WAV inverse consistency in low-dimensional interaction-trace space."""

    def __init__(
        self,
        infer_action: Callable[[TraceBundle, TraceBundle], np.ndarray],
        action_scale: float = 1.0,
        threshold: float = 0.5,
    ):
        self.infer_action = infer_action
        self.action_scale = action_scale
        self.threshold = threshold

    def verify(self, start: TraceBundle, goal: TraceBundle, proposed_action: np.ndarray) -> VerificationResult:
        inferred = np.asarray(self.infer_action(start, goal), dtype=float)
        proposed = np.asarray(proposed_action, dtype=float)
        if inferred.shape != proposed.shape:
            raise ValueError(f"Inferred/proposed action mismatch: {inferred.shape} != {proposed.shape}")
        error = float(np.mean((inferred - proposed) ** 2))
        score = float(np.exp(-error / max(self.action_scale**2, 1e-8)))
        return VerificationResult(
            score,
            score >= self.threshold,
            components={"trace_reachability": score},
            diagnostics={"action_mse": error, "inferred_action": inferred},
        )


class CompositeVerifier:
    """Conservative compositional reward with explicit abstention."""

    def __init__(self, threshold: float = 0.6, abstain_below: float = 0.35, mode: str = "geometric"):
        self.threshold = threshold
        self.abstain_below = abstain_below
        self.mode = mode

    def combine(self, results: dict[str, VerificationResult], weights: dict[str, float] | None = None) -> VerificationResult:
        if not results:
            raise ValueError("At least one verifier result is required")
        weights = weights or {name: 1.0 for name in results}
        values = np.asarray([np.clip(result.score, 1e-8, 1.0) for result in results.values()])
        ws = np.asarray([weights.get(name, 1.0) for name in results], dtype=float)
        if self.mode == "minimum":
            score = float(values.min())
        elif self.mode == "geometric":
            score = float(np.exp(np.average(np.log(values), weights=ws)))
        else:
            raise ValueError(f"Unknown aggregation mode: {self.mode}")
        abstained = any(result.abstained for result in results.values()) or score < self.abstain_below
        components = {name: result.score for name, result in results.items()}
        return VerificationResult(score, score >= self.threshold and not abstained, abstained, components)

