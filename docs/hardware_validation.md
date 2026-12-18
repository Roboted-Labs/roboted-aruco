# Hardware validation: what is and is not verified

This repository's CI tests software that can run without hardware. Everything below requires
a physical test. None of it has been done as part of this repository.

## What CI verifies (every push)

* Marker dictionary: all 36 IDs decode with OpenCV, with a quiet zone.
* Marker separation: minimum Hamming distance 4 across all four rotations.
* Geometry: 40 mm cube bounds; two materials; closed bodies (no open edges); outward triangles;
  flat-panel outlines; 3MF structure (two materials, valid triangle indices); STL byte layout; STEP
  reimport with matching volume.
* Coordinate conventions: each face basis is right-handed and outward; marker corners are
  upright as seen from outside.
* Pose estimation: exact recovery of synthetic poses; recovery under 0.3 px noise; RANSAC
  rejection of a corrupted marker; quaternion and rotation round trips.
* Tracking: end-to-end detection and pose from a rendered frame; hold and lost states.
* Calibration: round trip from synthetic board views recovers the focal length within 3 %.
* Transforms: Kabsch recovers exact rigid transforms and never returns a reflection.
* Recording and evaluation formats.

These tests use synthetic images. They do not measure real camera noise, lighting, motion
blur, printing error or real geometry error.

## Not verified (needs hardware)

| Item | Why it matters | How to verify |
|---|---|---|
| Slicer import (ELEGOO, OrcaSlicer, Flash Studio) | The 3MF writer is custom. Import has not been tested. | Open each file in each slicer, check object names and materials, slice, preview. |
| Printed marker readability | Print artefacts may shift corners or reduce contrast. | Print, then run the checks in quality_control.md section 3. |
| Printed dimensions and mass | Estimates only. | Calipers and scale (quality_control.md section 1). |
| Flat-panel assembly | Joint and glue method not tested. | Glue a sample set; measure outer dimensions and squareness. |
| Real camera calibration (GC2053 or other) | Intrinsics depend on the camera. | Calibrate with the real board (calibration.md). |
| Pose accuracy against ground truth | Synthetic error is not real error. | Measure a cube at known positions with a motion stage or CMM. Compare with the tracker. |
| Pose precision (jitter) | Depends on lighting, exposure and motion. | Static recording (quality_control.md section 4). |
| Camera-to-robot extrinsics | Must be established separately. | Robot touches known points; check the residual and a held-out point. |
| SO-101 / LeRobot grasping | No robot control code is included in this repository. | Grasp trials and `roboted-aruco evaluate`. |
| ROS 2 publisher | Needs a ROS 2 environment. | Run `examples/ros2_publish_poses.py` on a machine with ROS 2. |

## Synthetic accuracy (for orientation only)

`examples/synthetic_three_cube_demo.py` renders three cubes at 340–380 mm and 640 x 480 pixels.
The tracker recovered positions within 2–7 mm (typical marker reprojection RMS 0.7–1.3 px).
This is dominated by corner localisation at a low resolution and a small marker size. Use it to
check the software path, not as a measured accuracy.

![Synthetic three-cube overlay](synthetic_three_cube_overlay.png) For higher accuracy, use a higher
resolution, a larger marker, or a shorter working distance, and measure on hardware.
