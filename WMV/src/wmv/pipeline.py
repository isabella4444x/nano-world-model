from __future__ import annotations

from typing import Any, Sequence

from .interfaces import ActionExpert, TraceExtractor, TraceWorldModel, split_trace_example
from .keypoints import KeypointSelector
from .schemas import TraceBundle


class TracePipeline:
    """Selector-independent selection → extraction → world model → action stack."""

    def __init__(
        self,
        selector: KeypointSelector,
        extractor: TraceExtractor,
        world_model: TraceWorldModel | None = None,
        action_expert: ActionExpert | None = None,
    ):
        self.selector = selector
        self.extractor = extractor
        self.world_model = world_model
        self.action_expert = action_expert

    def extract(self, frames: Sequence[object]) -> TraceBundle:
        queries = self.selector.select(frames)
        return self.extractor.extract(frames, queries)

    def predict_trace(self, observation: Any, frames: Sequence[object], instruction: str, history_steps: int):
        if self.world_model is None:
            raise RuntimeError("No trace world model configured")
        observed = self.extract(frames)
        example = split_trace_example(observation, instruction, observed, history_steps)
        return self.world_model.predict_trace(example)

    def predict_action(self, trace: TraceBundle, robot_observation: Any, instruction: str):
        if self.action_expert is None:
            raise RuntimeError("No action expert configured")
        return self.action_expert.predict_action(trace, robot_observation, instruction)

