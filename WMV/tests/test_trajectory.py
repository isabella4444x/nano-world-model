import numpy as np

from wmv.trajectory import anchor_relative, camera_tracks_to_reference, lift_pixels_to_camera, trace_motion_features


def test_lift_and_reference_frame_cancel_camera_motion():
    uv = np.array([[[50.0, 50.0], [50.0, 50.0]]])
    depth = np.ones((1, 2))
    k = np.array([[100.0, 0, 50.0], [0, 100.0, 50.0], [0, 0, 1.0]])
    camera = lift_pixels_to_camera(uv, depth, k)
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, 0, 3] = 1.0
    reference = camera_tracks_to_reference(camera, poses)
    assert np.allclose(reference[0, 1], [1, 0, 1])


def test_anchor_and_sparse_motion_features():
    traces = np.array([[[1, 0, 1], [2, 0, 1]], [[1, 1, 1], [1, 2, 1]]], float)
    assert np.allclose(anchor_relative(traces)[0, 0], 0)
    assert trace_motion_features(traces).shape == (2, 8)

