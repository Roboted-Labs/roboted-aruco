"""Publish cube poses as geometry_msgs/PoseStamped under ROS 2.

Needs a sourced ROS 2 environment with rclpy and geometry_msgs. Not run in CI.
Set up the camera and calibration first; see docs/robot_integration.md.

    source /opt/ros/<distro>/setup.bash
    python examples/ros2_publish_poses.py --camera 0 --calibration calibration/camera.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roboted_aruco.calibration import CalibrationResult  # noqa: E402
from roboted_aruco.camera import frames, open_camera  # noqa: E402
from roboted_aruco.config import ProductRange  # noqa: E402
from roboted_aruco.ros2 import CubePosePublisher  # noqa: E402
from roboted_aruco.tracker import CubeTracker  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--calibration", default="calibration/camera.json")
    args = parser.parse_args()
    calibration = CalibrationResult.load(Path(args.calibration))
    product = ProductRange()
    tracker = CubeTracker(product, None, calibration.camera_matrix, calibration.dist_coeffs)
    publisher = CubePosePublisher()
    capture = open_camera(args.camera)
    try:
        for index, (frame, timestamp) in enumerate(frames(capture)):
            samples, _ = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), index, timestamp)
            publisher.publish(samples)
    finally:
        capture.release()
        publisher.close()


if __name__ == "__main__":
    main()
