import numpy as np

from wmv.dino import PatchFeatures
from wmv.trace_extraction import SemanticKeypointExtractor, movement_mask


def test_keypoint_budget_and_entities():
    rng = np.random.default_rng(2)
    features = rng.normal(size=(3, 4, 4, 12))
    features[:, :, :2, :3] += 5.0
    patches = PatchFeatures(features, [(80, 60)] * 3)
    points = SemanticKeypointExtractor(num_entities=3, keypoint_budget=8, seed=3).extract(patches)
    assert len(points) == 8
    assert all(0 <= p.xy[0] <= 80 and 0 <= p.xy[1] <= 60 for p in points)


def test_movement_filter_uses_trace_diameter():
    traces = np.zeros((2, 3, 2))
    traces[0, :, 0] = [0, 10, 45]
    traces[1, :, 0] = [0, 10, 20]
    assert movement_mask(traces, threshold_px=40).tolist() == [True, False]
