"""Turn logged cube poses into robot-frame grasp targets for an SO-101 / LeRobot setup.

This script only transforms numbers. It does not command a robot. Before any
use on hardware:

* the camera-to-robot transform must come from a separate extrinsic calibration
  (see docs/robot_integration.md) with residuals you have checked;
* the grasp offset below is a placeholder you must measure for your gripper.

    python examples/so101_cube_target.py --poses recordings/poses_X.csv \
        --transform calibration/camera_to_robot.json --cube A --last 20
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roboted_aruco.transforms import CameraToRobot, apply  # noqa: E402

# Offset from the cube origin to the grasp point, in the cube frame (metres).
# Placeholder: measure it for your gripper and cube orientation on the bench.
GRASP_OFFSET_CUBE_M = np.array([0.0, 0.0, 0.0])


def robot_frame_targets(pose_csv: Path, transform: CameraToRobot, cube: str, last: int) -> np.ndarray:
    rows = []
    with pose_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["cube_id"] == cube and row["valid"] == "1":
                rows.append([float(row["tx_m"]), float(row["ty_m"]), float(row["tz_m"])])
    if not rows:
        raise SystemExit(f"no valid samples for cube {cube} in {pose_csv}")
    camera_positions = np.asarray(rows[-last:])
    return apply(transform.transform, camera_positions)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--poses", required=True)
    parser.add_argument("--transform", required=True)
    parser.add_argument("--cube", default="A")
    parser.add_argument("--last", type=int, default=20, help="average over the last N valid samples")
    args = parser.parse_args()

    transform = CameraToRobot.load(Path(args.transform))
    if not transform.validated:
        print("note: transform is marked validated=false; treat targets as unverified.")
    targets = robot_frame_targets(Path(args.poses), transform, args.cube, args.last)
    centre = np.median(targets, axis=0)
    spread_mm = np.max(np.linalg.norm(targets - centre, axis=1)) * 1000
    grasp = centre + GRASP_OFFSET_CUBE_M
    print(f"cube {args.cube} robot-frame centre (m): x={centre[0]:.4f} y={centre[1]:.4f} z={centre[2]:.4f}")
    print(f"spread over {len(targets)} samples: {spread_mm:.1f} mm (max distance from median)")
    print(f"grasp target (m, uses placeholder offset): x={grasp[0]:.4f} y={grasp[1]:.4f} z={grasp[2]:.4f}")


if __name__ == "__main__":
    main()
