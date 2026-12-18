import cv2
import numpy as np
import pytest

from roboted_aruco.calibration import CalibrationResult, CharucoSpec, calibrate, detect_charuco
from roboted_aruco.config import ProductRange
from roboted_aruco.layout import full_layout
from roboted_aruco.synthetic import camera_matrix, render_frame, rotation_from_euler
from roboted_aruco.tracker import CubeTracker, TrackerSettings

SPEC = CharucoSpec()
PX_PER_SQUARE = 100
M_PER_SQUARE = SPEC.square_mm / 1000.0


def _board_image():
    board = SPEC.board()
    return board.generateImage((SPEC.squares_x * PX_PER_SQUARE, SPEC.squares_y * PX_PER_SQUARE), marginSize=0)


def _synthetic_board_views(K, count, seed=0):
    rng = np.random.default_rng(seed)
    src = _board_image()
    px_to_m = np.diag([M_PER_SQUARE / PX_PER_SQUARE, M_PER_SQUARE / PX_PER_SQUARE, 1.0])
    views = []
    while len(views) < count:
        R = rotation_from_euler(*rng.uniform(-25, 25, 3))
        t = np.array([rng.uniform(-0.04, 0.04), rng.uniform(-0.03, 0.03), rng.uniform(0.35, 0.5)])
        H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ px_to_m
        frame = cv2.warpPerspective(
            src, H, (640, 480), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255
        )
        frame = cv2.copyMakeBorder(frame, 0, 0, 0, 0, cv2.BORDER_CONSTANT, value=255)
        if detect_charuco(frame, SPEC) is not None:
            views.append(frame)
    return views


def test_calibration_recovers_intrinsics_from_synthetic_views():
    K = camera_matrix()
    views = _synthetic_board_views(K, 12)
    result = calibrate(views, SPEC)
    assert result.views_used == 12
    assert result.rms_px < 1.0
    assert result.camera_matrix[0, 0] == pytest.approx(K[0, 0], rel=0.03)
    assert result.camera_matrix[1, 1] == pytest.approx(K[1, 1], rel=0.03)


def test_calibration_refuses_too_few_views():
    with pytest.raises(ValueError, match="usable views"):
        calibrate([np.full((480, 640), 255, np.uint8)], SPEC)


def test_calibration_round_trip_json(tmp_path):
    result = CalibrationResult(camera_matrix(), np.zeros(5), (640, 480), 0.4, 12, SPEC)
    path = result.save(tmp_path / "cal.json")
    loaded = CalibrationResult.load(path)
    assert np.allclose(loaded.camera_matrix, result.camera_matrix)
    assert loaded.board == SPEC


def test_tracker_end_to_end_on_rendered_frame():
    product = ProductRange()
    K = camera_matrix()
    D = np.zeros((5, 1))
    R = rotation_from_euler(14, -24, 32)
    t = np.array([0.02, -0.01, 0.5])
    frame = render_frame(product, ["A"], R, t, K, D)
    tracker = CubeTracker(product, ["A"], K, D, TrackerSettings(hold_frames=2))
    samples, detections = tracker.process(frame, 0, 0.0)
    assert len(detections) >= 2
    sample = samples[0]
    assert sample.status == "tracked" and sample.valid
    assert np.linalg.norm(sample.translation_m - t) < 0.01
    assert sample.visible_markers >= 2


def test_tracker_holds_then_loses_a_cube():
    product = ProductRange()
    K = camera_matrix()
    D = np.zeros((5, 1))
    R = rotation_from_euler(14, -24, 32)
    t = np.array([0.0, 0.0, 0.5])
    tracker = CubeTracker(product, ["A"], K, D, TrackerSettings(hold_frames=2))
    good = render_frame(product, ["A"], R, t, K, D)
    empty = np.full_like(good, 255)
    tracker.process(good, 0, 0.0)
    held = tracker.process(empty, 1, 0.1)[0][0]
    assert held.status == "held" and not held.valid and held.translation_m is not None
    tracker.process(empty, 2, 0.2)
    lost = tracker.process(empty, 5, 0.5)[0][0]
    assert lost.status == "lost" and lost.translation_m is None


def test_tracker_ignores_cubes_it_was_not_asked_to_track():
    product = ProductRange()
    K = camera_matrix()
    D = np.zeros((5, 1))
    frame = render_frame(product, ["B"], rotation_from_euler(14, -24, 32), np.array([0, 0, 0.5]), K, D)
    tracker = CubeTracker(product, ["A"], K, D)
    samples, _ = tracker.process(frame, 0, 0.0)
    assert samples[0].status == "lost"
    assert set(full_layout(product, ["A"])) == set(range(6))
