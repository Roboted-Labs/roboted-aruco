"""Track cubes from a USB camera and record poses.

Requires a calibration file (see docs/calibration.md). Not tested with a physical
camera in CI; see docs/hardware_validation.md.

    python examples/track_from_camera.py --camera 0 --calibration calibration/camera.json --record recordings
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
from roboted_aruco.overlay import draw_tracking  # noqa: E402
from roboted_aruco.recording import PoseRecorder  # noqa: E402
from roboted_aruco.tracker import CubeTracker, TrackerSettings  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--calibration", default="calibration/camera.json")
    parser.add_argument("--record", default="recordings")
    parser.add_argument("--cubes", default="A,B,C")
    args = parser.parse_args()

    calibration = CalibrationResult.load(Path(args.calibration))
    product = ProductRange()
    letters = args.cubes.split(",")
    tracker = CubeTracker(
        product,
        letters,
        calibration.camera_matrix,
        calibration.dist_coeffs,
        TrackerSettings(max_rms_px=2.0, hold_frames=10),
    )
    capture = open_camera(args.camera)
    with PoseRecorder(Path(args.record), metadata={"cubes": letters, "note": "estimated poses"}) as recorder:
        for index, (frame, timestamp) in enumerate(frames(capture)):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            samples, detections = tracker.process(gray, index, timestamp)
            recorder.write(samples)
            cv2.imshow(
                "roboted-aruco",
                draw_tracking(
                    frame,
                    detections,
                    samples,
                    calibration.camera_matrix,
                    calibration.dist_coeffs,
                    product.geometry,
                ),
            )
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
