"""ArUco marker generation and verification using OpenCV's predefined dictionaries."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from roboted_aruco.config import ConfigError, _check_dictionary_name

UInt8Image = NDArray[np.uint8]
BoolGrid = NDArray[np.bool_]


def get_dictionary(name: str) -> cv2.aruco.Dictionary:
    _check_dictionary_name(name)
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def cells_per_side(dictionary: cv2.aruco.Dictionary, border_bits: int = 1) -> int:
    return int(dictionary.markerSize) + 2 * border_bits


def render_marker(dictionary: cv2.aruco.Dictionary, marker_id: int, pixels_per_cell: int = 20) -> UInt8Image:
    """Render a marker as a greyscale image with one pixel block per cell (border included)."""
    side = cells_per_side(dictionary) * pixels_per_cell
    return cv2.aruco.generateImageMarker(dictionary, marker_id, side, borderBits=1)


def marker_cells(dictionary: cv2.aruco.Dictionary, marker_id: int) -> BoolGrid:
    """Boolean grid, True where the cell is black. Row 0 is the top of the marker."""
    grid = cells_per_side(dictionary)
    image = render_marker(dictionary, marker_id, pixels_per_cell=20).astype(np.float64)
    means = image.reshape(grid, 20, grid, 20).mean(axis=(1, 3))
    return means < 127.0


def decode_with_margin(
    dictionary: cv2.aruco.Dictionary, marker_id: int, margin_cells: int = 2, pixels_per_cell: int = 12
) -> list[int]:
    """Decode a rendered marker surrounded by a white quiet zone. Returns all IDs found."""
    image = render_marker(dictionary, marker_id, pixels_per_cell)
    pad = margin_cells * pixels_per_cell
    canvas = np.full((image.shape[0] + 2 * pad, image.shape[1] + 2 * pad), 255, np.uint8)
    canvas[pad:-pad, pad:-pad] = image
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    _corners, ids, _rejected = detector.detectMarkers(canvas)
    return [] if ids is None else [int(i) for i in np.asarray(ids).reshape(-1)]


def inner_bits(dictionary: cv2.aruco.Dictionary, marker_id: int) -> BoolGrid:
    """The data bits of a marker (the grid without its black border)."""
    cells = marker_cells(dictionary, marker_id)
    return cells[1:-1, 1:-1]


def minimum_hamming_distance(dictionary: cv2.aruco.Dictionary, ids: list[int]) -> int:
    """Smallest bit distance between any two of the given IDs, over all four rotations.

    A larger value means the markers are harder to confuse. Rotation is included
    because a marker can be seen in any orientation on a cube.
    """
    if len(ids) < 2:
        raise ConfigError("need at least two IDs to compare")
    best: int | None = None
    for i, a in enumerate(ids):
        grid_a = inner_bits(dictionary, a)
        for b in ids[i + 1 :]:
            grid_b = inner_bits(dictionary, b)
            for turns in range(4):
                distance = int(np.count_nonzero(grid_a != np.rot90(grid_b, turns)))
                best = distance if best is None else min(best, distance)
    assert best is not None
    return best


def export_marker_images(
    dictionary_name: str, marker_ids: list[int], directory: Path, pixels_per_cell: int = 20
) -> list[Path]:
    """Write PNG files for the given IDs. Returns the written paths."""
    directory.mkdir(parents=True, exist_ok=True)
    dictionary = get_dictionary(dictionary_name)
    written: list[Path] = []
    for marker_id in marker_ids:
        path = directory / f"{dictionary_name}_id_{marker_id:02d}.png"
        if not cv2.imwrite(str(path), render_marker(dictionary, marker_id, pixels_per_cell)):
            raise OSError(f"could not write {path}")
        written.append(path)
    return written
