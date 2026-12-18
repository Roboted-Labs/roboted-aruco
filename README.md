# roboted-aruco

Parametric ArUco tracking cubes for robotics, from [RobotEd](https://roboted.ch) (Lehrshare GmbH).

The repository contains:

* a **CAD generator** for 40 mm tracking cubes with six OpenCV ArUco markers each, exported as
  multi-material 3MF, STEP and STL, plus JSON metadata;
* **camera calibration** from ChArUco boards;
* **6-DoF cube tracking** for several cubes at once, with overlays, validity flags and CSV/JSON recording;
* **robot integration helpers**: camera-to-robot transforms, pick-and-place evaluation, and an optional ROS 2 adapter.

> **Status.** This is research and prototype software. The CAD outputs, the printing settings and
> the pose estimates have **not** been validated on hardware. See
> [What is verified](#what-is-verified-and-what-is-not). Pose estimates are estimates, not verified ground truth.

## Gallery

Rendered with VTK from the CAD models (`scripts/render_gallery.py`). Renders are of the design, not photographs of printed parts.

| | |
|---|---|
| ![Marker atlas: IDs 0–35 with OpenCV DICT_4X4_50](docs/images/marker_atlas.png) | ![Cube A, monolithic](docs/images/cube_A_monolithic.png) |
| *Marker atlas, IDs 0–35* | *Cube A, monolithic: white body, flush black inlays* |
| ![Six-cube set on the bed](docs/images/set_six_on_bed.png) | ![Cube A flat-panel, exploded](docs/images/cube_A_flat_panel_exploded.png) |
| *Six-cube set (A–F) as laid out on the 256 mm bed* | *Cube A flat-panel plates, exploded* |
| ![Synthetic three-cube tracking overlay](docs/synthetic_three_cube_overlay.png) | |
| *Tracking overlay on a synthetic frame (`examples/synthetic_three_cube_demo.py`)* | |

## Standard product range

| Cube | Marker IDs | Notes |
|---|---|---|
| A | 0–5 | faces +Z, +X, +Y, −X, −Y, −Z |
| B | 6–11 | |
| C | 12–17 | |
| D | 18–23 | |
| E | 24–29 | |
| F | 30–35 | |

All markers use OpenCV's `DICT_4X4_50`. Each marker is 30 mm, with a 5 mm white margin, on a
40 mm cube face. The black cells are 5 mm. The marker patterns are identical, pixel for pixel, to
the earlier RobotEd prototype's markers (18 of 18 compared).

The default construction is a **hollow monolithic cube** (2 mm walls, 0.6 mm flush black inlays). It is
estimated at about 21.5 g, within the 20–30 g target. A solid cube would be about 79 g, so the hollow
design is used. The **flat-panel** construction produces six plates per cube for flat printing.

## Installation

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[cad,dev]"          # cad = CadQuery (generation), dev = pytest
```

For a reproducible environment, install the pinned set in `requirements-lock.txt` first, then the
package without re-resolving dependencies: `pip install -r requirements-lock.txt && pip install -e . --no-deps`.

Use `pip install -e .` alone for tracking and calibration without CAD. CadQuery is large,
so it is an optional extra. Generation commands need it.

Dependencies: NumPy, OpenCV (`opencv-python`, ArUco is included). Optional: CadQuery, pytest.
Third-party licences are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Quick start

```bash
# 1. Generate the standard range (single cubes, three-cube and six-cube sets)
roboted-aruco generate --out models/monolithic
roboted-aruco generate --out models/flat-panel --construction flat-panel

# 2. Export marker images for printing or checking, and verify they decode
roboted-aruco markers --out markers

# 3. Calibrate the camera with a printed ChArUco board (see docs/calibration.md)
roboted-aruco calibrate --camera 0 --output calibration/camera.json

# 4. Track cubes, show overlays, and record poses
roboted-aruco track --calibration calibration/camera.json --cubes A,B,C --show --record recordings

# 5. Summarise a pick-and-place trial log
roboted-aruco evaluate trials.csv --tolerance-mm 10

# 6. Fit a camera-to-robot transform from matched point lists
roboted-aruco fit-transform --source cam_points.csv --destination robot_points.csv
```

Run `roboted-aruco <command> --help` for every option. A custom product range can be supplied as JSON
with `--config` (see `configs/`).

## Outputs

**Generated models** (`models/`): for each cube, a 3MF with two named objects (`BODY (WHITE)` and
`ARUCO INLAYS (BLACK)`), a STEP assembly with the same parts, a binary STL per part, and a JSON file
with marker IDs, face normals and axes, and exact corners in the cube-centred frame. Sets are packed onto a
256 × 256 mm bed with 10 mm gaps.

**Tracking** (`--record DIR`): `poses_<session>.csv` and `poses_<session>.jsonl`, one row per cube per
frame, with timestamps, status, visible-marker count, reprojection RMS in pixels, translation in metres,
quaternion (x, y, z, w), and rotation matrix. Each record is labelled `pose_kind: estimate`.

Statuses:

| Status | Meaning | Valid |
|---|---|---|
| `tracked` | pose found, RMS within limit | yes |
| `ambiguous` | single face, second planar solution nearly as good | no (unless `--accept-ambiguous`) |
| `rejected` | RMS above limit, or pose behind the camera | no |
| `held` | no markers this frame; last pose repeated for up to `--hold-frames` frames | no |
| `lost` | no markers and nothing recent to hold | no |

## Coordinate conventions

* Cube frame: origin at the cube centre. Each face has an outward normal `n` and axes `u` (marker right)
  and `v` (marker up), with `u × v = n`. Corners are ordered top-left, top-right, bottom-right, bottom-left,
  as seen from outside the cube.
* Camera frame: OpenCV convention. Translations are in metres.
* A pose `(R, t)` maps cube points into the camera frame: `p_cam = R·p_cube + t`.
* Quaternions are `(x, y, z, w)` with `w ≥ 0`.

## Python API

```python
import cv2
from roboted_aruco.calibration import CalibrationResult
from roboted_aruco.config import ProductRange
from roboted_aruco.tracker import CubeTracker

calib = CalibrationResult.load("calibration/camera.json")
tracker = CubeTracker(ProductRange(), ["A", "B"], calib.camera_matrix, calib.dist_coeffs)
samples, detections = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), frame_index, timestamp)
```

## Repository layout

```
src/roboted_aruco/
  config.py        geometry and ID configuration (validated)
  layout.py        faces, marker corners and placement in the cube frame
  markers.py       OpenCV marker rendering, decoding, Hamming distance
  geometry.py      CadQuery models: monolithic and flat-panel constructions
  export.py        3MF, STL, STEP writers; mesh welding and edge checks
  batch.py         single, three-cube and six-cube generation with bed packing
  metadata.py      JSON metadata (IDs, faces, corners)
  calibration.py   ChArUco calibration, JSON storage
  estimation.py    per-cube PnP: IPPE for one face, RANSAC PnP for several
  tracker.py       multi-cube tracking, validity, hold/lost logic
  overlay.py       drawn overlays
  recording.py     CSV and JSON Lines recorder
  transforms.py    rigid transforms, Kabsch fit, cube pose in robot frame
  evaluation.py    pick-and-place metrics
  camera.py        OpenCV camera access
  ros2.py          optional ROS 2 adapter
  cli.py           command-line interface
configs/           product range JSON (monolithic and flat-panel)
models/            generated CAD for the standard range
markers/           marker PNGs (DICT_4X4_50, IDs 0–35)
docs/images/       rendered images for this README (from scripts/render_gallery.py)
scripts/           maintenance scripts (image rendering)
docs/              manufacturing, QC, calibration, robot integration, hardware validation
examples/          synthetic demo, camera tracking, SO-101 target, ROS 2 publisher
tests/             automated tests (synthetic images, no hardware)
```

## Testing

```bash
python -m pytest
```

The suite covers marker decoding and separation, cube geometry (closed bodies, outward triangles, outlines),
3MF/STL/STEP structure, coordinate conventions, synthetic pose recovery, RANSAC, calibration round-trips
from synthetic board views, rendered-frame tracking, transforms, recording and the CLI. Tests that need
CadQuery are skipped when it is not installed. The GitHub Actions workflow is configured for Python 3.11, 3.12 and 3.13. It has not yet been run on GitHub.

## What is verified and what is not

**Verified in this repository's tests (synthetic images, no hardware):** the items above in "Testing".

**Not verified:**

* **Slicer compatibility.** The 3MF files follow the 3MF core specification with base materials, but
  they have not been imported into ELEGOO Slicer, OrcaSlicer or Flashforge Flash Studio. Do not assume
  compatibility until you have tested it.
* **Printing.** No cube has been printed and measured. The printing settings in
  [docs/manufacturing.md](docs/manufacturing.md) are starting points.
* **Mass.** The 21.5 g value is a geometric estimate that excludes slicer effects.
* **Marker readability after printing and on real cameras.** See [docs/quality_control.md](docs/quality_control.md).
* **Pose accuracy.** The synthetic demo gives 2–7 mm at 340–380 mm and 640 × 480 pixels. That result comes
  from synthetic images and is not a measured accuracy.
* **Real cameras, including the GC2053.** The code uses standard OpenCV UVC access. It has not been tested
  with the GC2053.
* **SO-101 / LeRobot and ROS 2.** No robot driver is included. The examples are unrun.

The full list, with how to check each item, is in [docs/hardware_validation.md](docs/hardware_validation.md).

## Known limitations

* Each solid is closed (no open edges), but some edges are *pinch edges*: two black cells touch only at a
  corner, so the edge is shared by four faces. A strict manifold check rejects these. Monolithic bodies have
  4–10 pinch edges each (cubes A–F); flat-panel plates have 0–3. How slicers handle them has not been tested.
* Flat-panel plates reduce the white margin on the side faces to 3 mm where the plate is shortened (±X top and bottom; ±Y all sides).
* The flat-panel assembly joint is not validated.
* With a single marker visible, the pose can be ambiguous, and it is then reported as not valid by default.

## Contributing and licence

Code is MIT-licensed (see [LICENSE](LICENSE)). Third-party components keep their own licences
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
