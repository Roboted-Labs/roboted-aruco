import csv
import json

import numpy as np
import pytest

from roboted_aruco.calibration import CalibrationResult, CharucoSpec
from roboted_aruco.cli import main
from roboted_aruco.synthetic import camera_matrix


def test_markers_command_exports_and_verifies(tmp_path, capsys):
    code = main(["markers", "--out", str(tmp_path), "--cubes", "A,F"])
    out = capsys.readouterr().out
    assert code == 0
    assert "all IDs decode with OpenCV" in out
    assert len(list(tmp_path.glob("*.png"))) == 12


def test_unknown_cube_letter_is_a_clean_error(capsys):
    code = main(["markers", "--out", "unused", "--cubes", "Z"])
    assert code == 2
    assert "not in the product range" in capsys.readouterr().err


def test_evaluate_command(tmp_path, capsys):
    path = tmp_path / "t.csv"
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
        writer.writerow(["1", 0, 0, 0, 0.001, 0, 0, "true"])
    assert main(["evaluate", str(path)]) == 0
    assert "grasp success: 100.0%" in capsys.readouterr().out


def test_fit_transform_command(tmp_path, capsys):
    src = tmp_path / "src.csv"
    dst = tmp_path / "dst.csv"
    points = [(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1)]
    for path, rows in ((src, points), (dst, [(x + 1, y, z) for x, y, z in points])):
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["x", "y", "z"])
            writer.writerows(rows)
    out = tmp_path / "c2r.json"
    assert main(["fit-transform", "--source", str(src), "--destination", str(dst), "--output", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["validated"] is False
    assert data["T_robot_camera"][0][3] == pytest.approx(1.0)


def test_track_command_on_video_file_is_not_required_to_exist(tmp_path, capsys):
    calib = CalibrationResult(camera_matrix(), np.zeros(5), (640, 480), 0.2, 12, CharucoSpec())
    calib_path = calib.save(tmp_path / "cal.json")
    code = main(["track", "--video", str(tmp_path / "missing.mp4"), "--calibration", str(calib_path)])
    assert code == 2
    assert "could not open camera" in capsys.readouterr().err


def test_generate_command_single_cube(tmp_path, capsys):
    pytest.importorskip("cadquery")
    code = main(["generate", "--out", str(tmp_path), "--cubes", "A", "--formats", "json", "--sets", ""])
    assert code == 0
    assert (tmp_path / "single" / "cube-A.json").exists()
