"""Face geometry and marker placement in a cube-centred coordinate system.

Frame convention
----------------
* The origin is the centre of the cube. Axes are X, Y, Z, right-handed.
* Each face has an outward normal ``n`` and two in-face axes ``u`` (marker right)
  and ``v`` (marker up), chosen so that ``u x v == n``. Viewed from outside the
  cube, a marker on that face reads upright with ``u`` to the right.
* Corner order matches OpenCV's ArUco convention: top-left, top-right,
  bottom-right, bottom-left, in the marker's own image frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from roboted_aruco.config import CubeGeometry, ProductRange

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Face:
    name: str
    u: tuple[float, float, float]
    v: tuple[float, float, float]
    normal: tuple[float, float, float]

    def u_arr(self) -> FloatArray:
        return np.asarray(self.u, dtype=np.float64)

    def v_arr(self) -> FloatArray:
        return np.asarray(self.v, dtype=np.float64)

    def n_arr(self) -> FloatArray:
        return np.asarray(self.normal, dtype=np.float64)


# Order matters: marker ID offset k within a cube uses FACES[k].
# This is the same face order as the existing RobotEd prototype (cube A: +Z=0 ... -Z=5).
FACES: tuple[Face, ...] = (
    Face("+Z", (1, 0, 0), (0, 1, 0), (0, 0, 1)),
    Face("+X", (0, 1, 0), (0, 0, 1), (1, 0, 0)),
    Face("+Y", (-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    Face("-X", (0, -1, 0), (0, 0, 1), (-1, 0, 0)),
    Face("-Y", (1, 0, 0), (0, 0, 1), (0, -1, 0)),
    Face("-Z", (1, 0, 0), (0, -1, 0), (0, 0, -1)),
)


@dataclass(frozen=True)
class MarkerPlacement:
    """One marker on one face of one cube."""

    cube_id: str
    marker_id: int
    face: Face
    corners_mm: FloatArray  # (4, 3): TL, TR, BR, BL in cube-centred mm

    def corners_m(self) -> FloatArray:
        return self.corners_mm / 1000.0


def marker_corners_mm(face: Face, edge_mm: float, marker_mm: float) -> FloatArray:
    """Corners of a centred square marker on ``face`` in cube-centred millimetres."""
    half_edge = edge_mm / 2.0
    half = marker_mm / 2.0
    centre = face.n_arr() * half_edge
    u, v = face.u_arr(), face.v_arr()
    corners = np.stack(
        [
            centre - u * half + v * half,  # top-left
            centre + u * half + v * half,  # top-right
            centre + u * half - v * half,  # bottom-right
            centre - u * half - v * half,  # bottom-left
        ]
    )
    return corners


def face_by_name(name: str) -> Face:
    for face in FACES:
        if face.name == name:
            return face
    raise KeyError(f"unknown face {name!r}")


def cube_layout(product: ProductRange, letter: str) -> list[MarkerPlacement]:
    """All six marker placements for one cube, in face order."""
    geometry: CubeGeometry = product.geometry
    placements: list[MarkerPlacement] = []
    for face, marker_id in zip(FACES, product.ids_for(letter), strict=False):
        placements.append(
            MarkerPlacement(
                cube_id=letter,
                marker_id=marker_id,
                face=face,
                corners_mm=marker_corners_mm(face, geometry.edge_mm, geometry.marker_mm),
            )
        )
    return placements


def full_layout(product: ProductRange, letters: list[str] | None = None) -> dict[int, MarkerPlacement]:
    """Map marker ID -> placement for the requested cubes (all cubes by default)."""
    selected = letters if letters else product.letters()
    mapping: dict[int, MarkerPlacement] = {}
    for letter in selected:
        for placement in cube_layout(product, letter):
            mapping[placement.marker_id] = placement
    return mapping


def cube_corners_mm(edge_mm: float) -> FloatArray:
    """The eight corners of the cube, in the same frame as the markers."""
    h = edge_mm / 2.0
    return np.array(
        [[sx * h, sy * h, sz * h] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)],
        dtype=np.float64,
    )
