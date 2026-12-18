"""Synthetic scene rendering: project a known cube pose into an image (tests and demos).

Markers are rendered from OpenCV's own dictionary and warped onto a white canvas,
so detection and PnP are exercised on real ArUco patterns without hardware.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from roboted_aruco.config import ProductRange
from roboted_aruco.layout import MarkerPlacement, cube_layout
from roboted_aruco.markers import get_dictionary, render_marker

QUIET_PX = 20  # white quiet zone around a rendered marker (one cell at 20 px/cell)


def camera_matrix(
    fx: float = 600.0, fy: float = 600.0, cx: float = 320.0, cy: float = 240.0
) -> NDArray[np.float64]:
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]], dtype=np.float64)


def rotation_from_euler(rx_deg: float, ry_deg: float, rz_deg: float) -> NDArray[np.float64]:
    rvec = np.deg2rad([rx_deg, ry_deg, rz_deg]).reshape(3, 1)
    matrix, _ = cv2.Rodrigues(rvec)
    return np.asarray(matrix, dtype=np.float64)


def visible_placements(
    product: ProductRange, letter: str, R: NDArray[np.float64], t_m: NDArray[np.float64]
) -> list[MarkerPlacement]:
    """Placements whose face normal points towards the camera (front-facing faces)."""
    camera_centre = -R.T @ t_m  # camera position in the cube frame, metres
    half = product.geometry.edge_mm / 2000.0
    out = []
    for placement in cube_layout(product, letter):
        normal = placement.face.n_arr()
        face_centre = normal * half
        if float(np.dot(normal, camera_centre - face_centre)) > 0:
            out.append(placement)
    return out


def project_marker_corners(
    placement: MarkerPlacement,
    R: NDArray[np.float64],
    t_m: NDArray[np.float64],
    K: NDArray[np.float64],
    D: NDArray[np.float64],
) -> NDArray[np.float64]:
    rvec, _ = cv2.Rodrigues(R)
    image, _ = cv2.projectPoints(placement.corners_m(), rvec, t_m.reshape(3, 1), K, D)
    return np.asarray(image, dtype=np.float64).reshape(4, 2)


def render_frame(
    product: ProductRange,
    letters: list[str],
    R: NDArray[np.float64],
    t_m: NDArray[np.float64],
    K: NDArray[np.float64],
    D: NDArray[np.float64],
    size: tuple[int, int] = (640, 480),
) -> NDArray[np.uint8]:
    """Greyscale frame with every front-facing marker of the given cubes drawn at its true pose."""
    dictionary = get_dictionary(product.geometry.dictionary)
    canvas = np.full((size[1], size[0]), 255, dtype=np.uint8)
    side = 120  # marker body in pixels (6 cells x 20 px)
    total = side + 2 * QUIET_PX
    src = np.array(
        [
            [QUIET_PX, QUIET_PX],
            [QUIET_PX + side, QUIET_PX],
            [QUIET_PX + side, QUIET_PX + side],
            [QUIET_PX, QUIET_PX + side],
        ],
        dtype=np.float32,
    )
    for letter in letters:
        for placement in visible_placements(product, letter, R, t_m):
            img = np.full((total, total), 255, dtype=np.uint8)
            img[QUIET_PX : QUIET_PX + side, QUIET_PX : QUIET_PX + side] = render_marker(
                dictionary, placement.marker_id, 20
            )
            dst = project_marker_corners(placement, R, t_m, K, D).astype(np.float32)
            H = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(
                img, H, size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255
            )
            canvas = np.minimum(canvas, warped)
    return canvas
