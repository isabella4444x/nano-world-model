import numpy as np

from wmv.schemas import Keypoint, Predicate, TraceBundle, VerificationResult
from wmv.verifier import CompositeVerifier, SemanticPredicateVerifier, TraceReachabilityVerifier


def bundle(x):
    return TraceBundle(np.asarray(x), np.ones((1, 2), bool), [Keypoint((0, 0), 0, 0)], np.array([0]))


def test_semantic_and_trace_composition():
    semantic = SemanticPredicateVerifier(lambda obs, act, q, answer: 0.8)
    sem = semantic.verify(None, None, [Predicate("is object grasped?")])
    trace = TraceReachabilityVerifier(lambda start, goal: np.array([0.2, -0.1]))
    dyn = trace.verify(bundle([[[0, 0, 1], [0, 0, 1]]]), bundle([[[0, 0, 1], [1, 0, 1]]]), np.array([0.2, -0.1]))
    result = CompositeVerifier(threshold=0.7).combine({"semantic": sem, "trace": dyn})
    assert result.accepted
    assert result.score > 0.8


def test_abstention_is_conservative():
    result = CompositeVerifier(abstain_below=0.4).combine({"x": VerificationResult(0.2, False)})
    assert result.abstained and not result.accepted
