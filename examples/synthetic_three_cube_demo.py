"""Render three cubes at known poses, track them, and save an overlay image.

No camera or robot is needed. This checks the full detection -> pose -> overlay
path on synthetic images. It does not measure real-world accuracy.

    python examples/synthetic_three_cube_demo.py --out demo_overlay.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow running from a checkout

from roboted_aruco.config import ProductRange  # noqa: E402
from roboted_aruco.overlay import draw_tracking  # noqa: E402
from roboted_aruco.pose import rotation_matrix_from_rvec  # noqa: E402
from roboted_aruco.synthetic import camera_matrix, render_frame  # noqa: E402
from roboted_aruco.tracker import CubeTracker  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="demo_overlay.png")
    args = parser.parse_args()

    product = ProductRange()
    K = camera_matrix()
    D = np.zeros((5, 1))
    poses = {
        "A": (rotation_matrix_from_rvec(np.array([0.25, -0.45, 0.6])), np.array([-0.07, 0.0, 0.36])),
        "B": (rotation_matrix_from_rvec(np.array([-0.2, 0.5, -0.3])), np.array([0.0, -0.02, 0.34])),
        "C": (rotation_matrix_from_rvec(np.array([0.4, 0.1, 0.9])), np.array([0.07, 0.02, 0.38])),
    }
    frame = np.full((480, 640), 255, np.uint8)
    for letter, (R, t) in poses.items():
        frame = np.minimum(frame, render_frame(product, [letter], R, t, K, D))

    tracker = CubeTracker(product, ["A", "B", "C"], K, D)
    samples, detections = tracker.process(frame, 0, 0.0)
    for sample in samples:
        truth = poses[sample.cube_id][1]
        if sample.translation_m is None:
            print(f"cube {sample.cube_id}: {sample.status}")
            continue
        error_mm = float(np.linalg.norm(sample.translation_m - truth) * 1000)
        print(
            f"cube {sample.cube_id}: {sample.status}, markers={sample.visible_markers}, "
            f"rms={sample.reprojection_rms_px:.3f}px, position error vs synthetic truth={error_mm:.2f} mm"
        )

    overlay = draw_tracking(
        cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), detections, samples, K, D, product.geometry
    )
    cv2.imwrite(args.out, overlay)
    print(f"overlay written to {args.out}")


if __name__ == "__main__":
    main()
