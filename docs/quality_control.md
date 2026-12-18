# Quality-control checklist

Use this checklist for every batch. Record the values in a QC sheet, not in this file.
Limits are proposed starting values; set your own after the first batch.

## 1. Dimensional accuracy

Measure with calipers (0.02 mm resolution) at room temperature, after the parts have cooled.

| Check | Method | Proposed limit |
|---|---|---|
| Outer edge, each axis | three edges per axis, averaged | 40.0 ± 0.3 mm |
| Face squareness | diagonal difference on each face | ≤ 0.4 mm |
| Wall thickness | caliper through an open cut, or CT for the sample | 2.0 ± 0.2 mm |
| Inlay depth | depth gauge at three pockets | 0.6 ± 0.1 mm |
| Mass | scale, 0.01 g | 20–30 g (estimate: 21.5 g, see manufacturing.md) |
| Face flatness | straightedge and feeler gauge | ≤ 0.2 mm across any face |

Flat-panel plates: check each plate's outline against the table in
[manufacturing.md](manufacturing.md#5-flat-panel-assembly) before gluing.

## 2. Marker geometry

| Check | Method | Proposed limit |
|---|---|---|
| Marker size | outer black edge to edge, two directions | 30.0 ± 0.3 mm |
| Cell size | 6 cells across the marker | 5.0 ± 0.2 mm per cell |
| White margin | white border to cube edge | 5.0 ± 0.3 mm (3 mm on the shortened flat-panel sides, see manufacturing.md) |
| Inlay flush | straightedge across the marker | no step > 0.1 mm |
| Correct ID | visual compare with `markers/` PNG | exact match |

## 3. Marker readability (requires a camera and calibration)

Run the tracker on each new cube with the calibrated camera (see calibration.md).

```bash
roboted-aruco track --calibration calibration/camera.json --cubes A --show --max-frames 300
```

| Check | Method | Proposed limit |
|---|---|---|
| Decode | each of the 6 faces shown in turn | all 6 IDs decoded, no swaps |
| Distance range | 300, 500 and 700 mm | decoded at all three |
| Viewing angle | up to 45° tilt on each side | decoded on at least 4 faces |
| Reprojection error | `rms_px` in the recording | median ≤ 1.0 px |
| Visible markers | `visible_markers` column | ≥ 2 markers at 500 mm, 3 or more in a typical view |
| Lighting | normal room light, then the operating light | decoded under both |

## 4. Pose stability (requires a camera)

* Hold a cube still for 300 frames. Compute the standard deviation of `tx_m, ty_m, tz_m`.
  Proposed limit: ≤ 0.5 mm at 500 mm.
* Record the rotation jitter of `quaternion_xyzw`. Proposed limit: ≤ 0.5°.
* These are precision figures, not accuracy. Accuracy needs a reference (see
  hardware_validation.md).

## 5. Grasping test (requires the robot)

* 30 grasp attempts per cube, cube placed at randomised positions in the workspace.
* Record the grasp result (1/0) and the placement error in the evaluation CSV.
* Proposed acceptance: grasp success ≥ 90 %, placement within 10 mm for ≥ 85 % of attempts.
* Run `roboted-aruco evaluate trials.csv --tolerance-mm 10` and archive the output with the batch.

## 6. Batch record

| Field | Value |
|---|---|
| Batch / date | |
| Construction (monolithic / flat-panel) | |
| Printer, filament, layer height | |
| Repository commit or version | |
| Cube IDs in batch | |
| Pass / fail per check | |
| Inspector | |
