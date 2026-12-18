import csv
import json

import numpy as np
import pytest

from roboted_aruco.config import ConfigError
from roboted_aruco.evaluation import load_trials, summarise
from roboted_aruco.pose import TrackSample
from roboted_aruco.recording import PoseRecorder
from roboted_aruco.synthetic import rotation_from_euler
from roboted_aruco.transforms import (
    CameraToRobot,
    apply,
    cube_pose_in_robot,
    estimate_rigid_transform,
    invert,
    make_transform,
)


def _random_rigid(seed):
    rng = np.random.default_rng(seed)
    R = rotation_from_euler(*rng.uniform(-90, 90, 3))
    t = rng.uniform(-0.5, 0.5, 3)
    return make_transform(R, t)


def test_kabsch_recovers_exact_rigid_transform():
    T = _random_rigid(7)
    src = np.random.default_rng(2).uniform(-0.3, 0.3, (8, 3))
    dst = apply(T, src)
    fit = estimate_rigid_transform(src, dst)
    assert np.allclose(fit.transform, T, atol=1e-9)
    assert fit.rms_residual_m < 1e-9
    assert np.isclose(np.linalg.det(fit.transform[:3, :3]), 1.0)


def test_kabsch_reports_noise_in_residual():
    T = _random_rigid(3)
    rng = np.random.default_rng(4)
    src = rng.uniform(-0.3, 0.3, (12, 3))
    dst = apply(T, src) + rng.normal(0, 0.002, (12, 3))
    fit = estimate_rigid_transform(src, dst)
    assert 0.0005 < fit.rms_residual_m < 0.004


def test_kabsch_never_returns_a_reflection():
    src = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    dst = src * np.array([1, 1, -1])  # mirror image: a proper rotation cannot fit it exactly
    fit = estimate_rigid_transform(src, dst)
    assert np.isclose(np.linalg.det(fit.transform[:3, :3]), 1.0)
    assert fit.rms_residual_m > 0


def test_collinear_points_are_rejected():
    src = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0.0]])
    with pytest.raises(ConfigError):
        estimate_rigid_transform(src, src + 1)


def test_inverse_and_cube_pose_composition():
    T_rc = _random_rigid(11)
    assert np.allclose(invert(invert(T_rc)), T_rc)
    sample = TrackSample(
        0.0,
        0,
        "A",
        "tracked",
        True,
        3,
        (0, 1, 2),
        0.5,
        np.array([0.1, 0.0, 0.4]),
        np.eye(3),
        np.array([0, 0, 0, 1.0]),
    )
    pose = cube_pose_in_robot(T_rc, sample)
    assert np.allclose(pose[:3, 3], apply(T_rc, sample.translation_m)[0])


def test_camera_to_robot_file_round_trip(tmp_path):
    T = _random_rigid(5)
    saved = CameraToRobot(T, "test", 0.001, 6, validated=False).save(tmp_path / "c2r.json")
    loaded = CameraToRobot.load(saved)
    assert np.allclose(loaded.transform, T)
    assert loaded.validated is False
    assert json.loads(saved.read_text())["schema"] == "roboted-aruco/camera-to-robot/1"


def test_recorder_writes_csv_and_jsonl(tmp_path):
    sample = TrackSample(
        1700000000.5,
        3,
        "B",
        "tracked",
        True,
        2,
        (6, 9),
        0.7,
        np.array([0.01, 0.02, 0.3]),
        np.eye(3),
        np.array([0, 0, 0, 1.0]),
    )
    with PoseRecorder(tmp_path, session="t1", metadata={"note": "test"}) as rec:
        rec.write([sample])
    with (tmp_path / "poses_t1.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["cube_id"] == "B"
    assert rows[0]["tz_m"] == "0.300000000"
    assert rows[0]["valid"] == "1"
    line = json.loads((tmp_path / "poses_t1.jsonl").read_text().splitlines()[0])
    assert line["pose_kind"] == "estimate"
    assert line["marker_ids"] == [6, 9]
    assert (tmp_path / "session_t1.json").exists()


def test_recorder_writes_empty_pose_fields_for_lost_cube(tmp_path):
    lost = TrackSample(1.0, 0, "C", "lost", False, 0, (), None, None, None, None)
    with PoseRecorder(tmp_path, session="t2") as rec:
        rec.write([lost])
    row = list(csv.DictReader((tmp_path / "poses_t2.csv").open(newline="")))[0]
    assert row["status"] == "lost"
    assert row["tx_m"] == ""


def test_evaluation_summary(tmp_path):
    path = tmp_path / "trials.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "trial_id",
                "target_x_m",
                "target_y_m",
                "target_z_m",
                "achieved_x_m",
                "achieved_y_m",
                "achieved_z_m",
                "grasped",
            ]
        )
        writer.writerow(["1", 0.2, 0.0, 0.02, 0.2, 0.0, 0.02, 1])
        writer.writerow(["2", 0.2, 0.0, 0.02, 0.2, 0.012, 0.02, 1])
        writer.writerow(["3", 0.2, 0.0, 0.02, 0.2, 0.0, 0.02, 0])
    summary = summarise(load_trials(path), tolerance_m=0.01)
    assert summary.trials == 3
    assert summary.grasp_success_rate == pytest.approx(2 / 3)
    assert summary.placement_success_rate == pytest.approx(2 / 3)
    assert summary.max_error_m == pytest.approx(0.012)


def test_evaluation_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("trial_id,target_x_m\n1,0.1\n")
    with pytest.raises(ConfigError, match="missing columns"):
        load_trials(path)
