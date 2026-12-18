"""Drawing helpers: marker outlines, cube bounding boxes, axes and text labels."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from roboted_aruco.config import CubeGeometry
from roboted_aruco.estimation import MarkerDetection
from roboted_aruco.layout import cube_corners_mm
from roboted_aruco.pose import TrackSample

COLOURS = {
    "tracked": (0, 200, 0),
    "ambiguous": (0, 200, 255),
    "rejected": (0, 0, 255),
    "held": (255, 160, 0),
    "lost": (128, 128, 128),
}
EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def draw_tracking(
    frame: NDArray[np.uint8],
    detections: Sequence[MarkerDetection],
    samples: Sequence[TrackSample],
    K: NDArray[np.float64],
    D: NDArray[np.float64],
    geometry: CubeGeometry,
) -> NDArray[np.uint8]:
    out = frame.copy()
    if detections:
        corners = [d.corners_px.reshape(1, 4, 2).astype(np.float32) for d in detections]
        ids = np.array([[d.marker_id] for d in detections], dtype=np.int32)
        cv2.aruco.drawDetectedMarkers(out, corners, ids)
    corners_cube = cube_corners_mm(geometry.edge_mm) / 1000.0
    for sample in samples:
        colour = COLOURS.get(sample.status, (255, 255, 255))
        if sample.translation_m is None or sample.rvec is None:
            continue
        cv2.drawFrameAxes(
            out, K, D, sample.rvec, sample.translation_m.reshape(3, 1), geometry.edge_mm / 1000.0 * 0.75, 2
        )
        projected, _ = cv2.projectPoints(corners_cube, sample.rvec, sample.translation_m.reshape(3, 1), K, D)
        pts = np.asarray(projected, dtype=np.int32).reshape(-1, 2)
        for a, b in EDGES:
            cv2.line(out, tuple(pts[a]), tuple(pts[b]), colour, 1, cv2.LINE_AA)
        x, y, z = sample.translation_m
        rms = "-" if sample.reprojection_rms_px is None else f"{sample.reprojection_rms_px:.2f}px"
        label = (
            f"{sample.cube_id} {sample.status} n={sample.visible_markers} rms={rms} "
            f"x={x:+.3f} y={y:+.3f} z={z:+.3f} m"
        )
        origin = tuple(pts[0] + np.array([0, -8]))
        cv2.putText(out, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    return out
