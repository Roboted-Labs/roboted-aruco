"""JSON metadata for each cube: marker IDs, face orientations and exact 3D corners.

All corner coordinates are in the cube-centred frame described in ``layout.py``.
Values are in millimetres in the ``*_mm`` fields and metres in ``*_m`` fields.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from roboted_aruco import __version__
from roboted_aruco.config import ProductRange
from roboted_aruco.geometry import CubeModel
from roboted_aruco.layout import cube_corners_mm, cube_layout

SCHEMA = "roboted-aruco/cube-metadata/1"
CORNER_ORDER = ["top_left", "top_right", "bottom_right", "bottom_left"]


def cube_metadata(product: ProductRange, letter: str, model: CubeModel | None = None) -> dict[str, Any]:
    geometry = product.geometry
    placements = cube_layout(product, letter)
    faces = []
    for placement in placements:
        corners = placement.corners_mm
        faces.append(
            {
                "face": placement.face.name,
                "marker_id": placement.marker_id,
                "normal": _round(placement.face.n_arr()),
                "u_axis": _round(placement.face.u_arr()),
                "v_axis": _round(placement.face.v_arr()),
                "corner_order": CORNER_ORDER,
                "corners_mm": _round(corners, 3),
                "corners_m": _round(corners / 1000.0, 6),
            }
        )
    data: dict[str, Any] = {
        "schema": SCHEMA,
        "generator": {"name": "roboted-aruco", "version": __version__},
        "status": "CAD-derived reference geometry; not verified against a printed cube",
        "cube_id": letter,
        "marker_ids": list(product.ids_for(letter)),
        "dictionary": geometry.dictionary,
        "coordinate_system": {
            "origin": "centre of the cube",
            "units": "mm (corners_mm) and m (corners_m)",
            "axes": "right-handed; each face's u (marker right) x v (marker up) = outward normal",
            "pose_convention": "a pose (R, t) maps cube-frame points into the camera frame: p_cam = R @ p_cube + t",
            "corner_order": CORNER_ORDER,
        },
        "dimensions_mm": {
            "cube_edge": geometry.edge_mm,
            "marker": geometry.marker_mm,
            "white_margin": round(geometry.margin_mm, 6),
            "cell": round(geometry.cell_mm, 6),
            "wall": geometry.wall_mm,
            "inlay_depth": geometry.inlay_depth_mm,
        },
        "construction": geometry.construction,
        "cube_corners_mm": _round(cube_corners_mm(geometry.edge_mm), 3),
        "faces": faces,
    }
    if model is not None:
        data["mass_estimate_g"] = round(model.mass_estimate_g(), 2)
        data["mass_basis"] = (
            "geometric volume of printed solids x nominal PLA density "
            f"({geometry.density_g_cm3} g/cm3); excludes infill, supports and purge; estimate only"
        )
    return data


def write_metadata(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def _round(values: Any, digits: int = 6) -> Any:
    arr = np.asarray(values, dtype=float)
    rounded = np.round(arr, digits)
    rounded = np.where(rounded == 0.0, 0.0, rounded)  # avoid -0.0 in JSON
    return rounded.tolist()
