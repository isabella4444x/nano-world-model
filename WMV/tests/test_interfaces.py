import numpy as np

from wmv.interfaces import split_trace_example
from wmv.keypoints import ManualKeypointSelector, PrecomputedKeypointSelector
from wmv.schemas import TraceBundle


def test_manual_and_precomputed_selectors_have_same_downstream_contract():
    manual = ManualKeypointSelector([(10, 20), (30, 40)], entity_ids=[2, 2]).select([])
    precomputed = PrecomputedKeypointSelector(manual).select([])
    assert manual == precomputed
    trace = TraceBundle(np.zeros((2, 5, 3)), np.ones((2, 5), bool), manual, np.array([2, 2]))
    example = split_trace_example(None, "move object", trace, history_steps=2)
    assert example.history_xyz.shape == (2, 2, 3)
    assert example.future_xyz.shape == (2, 3, 3)

