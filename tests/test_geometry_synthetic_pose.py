import numpy as np
import pytest

from roboted_aruco.config import ProductRange
from roboted_aruco.estimation import estimate_cube_pose
from roboted_aruco.layout import full_layout
from roboted_aruco.pose import (
    matrix_from_quaternion,
    quaternion_from_matrix,
    rotation_matrix_from_rvec,
    rvec_from_rotation_matrix,
)
from roboted_aruco.synthetic import (
    camera_matrix,
    project_marker_corners,
    rotation_from_euler,
    visible_placements,
)

D0 = np.zeros((5, 1))


def _observations(product, letter, R, t_m, K, D, noise_px=0.0, seed=0):
    rng = np.random.default_rng(seed)
    obs = {}
    for p in visible_placements(product, letter, R, t_m):
        corners = project_marker_corners(p, R, t_m, K, D)
        if noise_px:
            corners = corners + rng.normal(0, noise_px, corners.shape)
        obs[p.marker_id] = corners
    return obs


def _rotation_error_deg(a, b):
    rel = a.T @ b
    cos = np.clip((np.trace(rel) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(cos)))


@pytest.mark.parametrize("euler", [(15, -25, 40), (-30, 35, -70), (5, 45, 10)])
def test_multi_face_pose_recovered_exactly_without_noise(euler):
    product = ProductRange()
    K = camera_matrix()
    R = rotation_from_euler(*euler)
    t = np.array([0.02, -0.015, 0.45])
    obs = _observations(product, "A", R, t, K, D0)
    assert len(obs) >= 2
    est = estimate_cube_pose("A", obs, full_layout(product), K, D0)
    assert est is not None
    assert np.linalg.norm(est.tvec_m - t) < 1e-6
    assert _rotation_error_deg(est.rotation_matrix, R) < 1e-4
    assert est.rms_px < 1e-3
    assert est.z_positive


def test_pose_with_pixel_noise_stays_within_expected_bounds():
    product = ProductRange()
    K = camera_matrix()
    R = rotation_from_euler(12, -20, 30)
    t = np.array([-0.03, 0.02, 0.5])
    obs = _observations(product, "A", R, t, K, D0, noise_px=0.3, seed=3)
    est = estimate_cube_pose("A", obs, full_layout(product), K, D0)
    assert est is not None
    assert np.linalg.norm(est.tvec_m - t) < 0.005  # 5 mm at 0.5 m with 0.3 px noise
    assert _rotation_error_deg(est.rotation_matrix, R) < 2.0


def test_ransac_rejects_a_corrupted_marker():
    product = ProductRange()
    K = camera_matrix()
    R = rotation_from_euler(10, -15, 25)
    t = np.array([0.0, 0.0, 0.45])
    obs = _observations(product, "A", R, t, K, D0)
    first = sorted(obs)[0]
    obs[first] = obs[first] + np.array([60.0, -40.0])  # gross corruption on one marker
    est = estimate_cube_pose("A", obs, full_layout(product), K, D0)
    assert est is not None
    assert first not in est.inlier_markers
    assert np.linalg.norm(est.tvec_m - t) < 0.002


def test_identity_pose_shows_single_face_only():
    product = ProductRange()
    K = camera_matrix()
    obs = _observations(product, "A", rotation_from_euler(0, 0, 0), np.array([0.0, 0.0, 0.4]), K, D0)
    assert len(obs) == 1


def test_single_marker_pose_is_reported_and_flagged_when_ambiguous_or_not():
    product = ProductRange()
    K = camera_matrix()
    R = rotation_from_euler(20, 25, 0)
    t = np.array([0.0, 0.0, 0.4])
    visible = visible_placements(product, "A", R, t)
    one = visible[0]
    obs = {one.marker_id: project_marker_corners(one, R, t, K, D0)}
    est = estimate_cube_pose("A", obs, full_layout(product), K, D0)
    assert est is not None
    assert est.z_positive
    assert est.rms_px < 1e-2
    assert est.marker_ids == (one.marker_id,)


def test_no_detections_for_cube_returns_none():
    product = ProductRange()
    K = camera_matrix()
    assert estimate_cube_pose("A", {}, full_layout(product), K, D0) is None
    # Markers of another cube must not be used.
    R = rotation_from_euler(0, 0, 0)
    obs_b = _observations(product, "B", R, np.array([0, 0, 0.4]), K, D0)
    assert estimate_cube_pose("A", obs_b, full_layout(product), K, D0) is None


def test_quaternion_round_trip_and_sign_convention():
    rng = np.random.default_rng(1)
    for _ in range(20):
        R = rotation_from_euler(*rng.uniform(-180, 180, 3))
        q = quaternion_from_matrix(R)
        assert np.isclose(np.linalg.norm(q), 1.0)
        assert q[3] >= 0
        assert np.allclose(matrix_from_quaternion(q), R, atol=1e-9)


def test_rvec_round_trip():
    R = rotation_from_euler(33, -12, 80)
    assert np.allclose(rotation_matrix_from_rvec(rvec_from_rotation_matrix(R)), R, atol=1e-9)
