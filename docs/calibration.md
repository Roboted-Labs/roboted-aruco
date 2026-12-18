# Camera calibration

The tracker needs the camera intrinsics: the camera matrix and distortion coefficients. They
come from a ChArUco board. The calibration is in pixels and is stored as JSON. Translations
from the tracker are in metres.

## 1. Print the board

The default board is 7 x 5 squares, 30 mm per square, with 22 mm markers, DICT_4X4_50.
Print it flat (no scaling, "actual size") on rigid card, then measure a square with a
calipers. If the measured square differs from 30 mm by more than 0.2 mm, pass the measured
value:

```bash
roboted-aruco calibrate --images photos/ --square-mm 30.1 --marker-mm 22.1
```

## 2. Capture views

Use a live camera, or a folder of photos:

```bash
roboted-aruco calibrate --camera 0 --output calibration/camera.json   # SPACE keeps a view, Q finishes
roboted-aruco calibrate --images photos/ --output calibration/camera.json
```

* Take **15–25 views** with the board filling different parts of the frame.
* Tilt the board to about 30–45° in several directions.
* Include views where the corners reach the image edges.
* Keep the focus locked. Autofocus changes the intrinsics.

The command refuses fewer than 8 usable views, and reports the RMS reprojection error.

## 3. Check the result

* RMS reprojection error **≤ 0.5 px** is good. Above 1 px, check the board flatness and square
  size, and re-capture.
* Compare the focal lengths `fx` and `fy`. They should be close for a square-pixel camera.

## 4. Notes for the GC2053 and other USB cameras

RobotEd's GC2053 is an ordinary USB UVC camera. The calibration procedure is the same.
Lock the exposure and focus while capturing and while tracking. The GC2053 has **not been
calibrated or tested with this repository**. Record the resolution you use. Calibrate at the
same resolution and frame rate that you track at.

`calibration/camera.json` is specific to one camera and one resolution. Keep one file per camera
and resolution, and name them accordingly (for example `calibration/gc2053_640x480.json`). Files
named `calibration/*.local.json` are git-ignored, so use that suffix for private calibrations.
