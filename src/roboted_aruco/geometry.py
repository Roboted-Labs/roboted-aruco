"""CAD generation for tracking cubes (requires the optional ``cad`` extra: CadQuery).

Two constructions are supported:

``monolithic`` (default)
    One hollow cube shell with ``wall_mm`` walls. Each face carries a pocket
    for every black marker cell, ``inlay_depth_mm`` deep, filled by a separate
    black *inlay* solid. Outer faces are flush. Print orientation: marker -Z on the bed.

``flat-panel``
    Six separate plates, one per face, that can be printed flat in parallel and
    glued into a cube. Plate outlines follow a fixed rule that keeps every
    marker centred on its plate: the top and bottom plates are ``edge x edge``,
    the plates on +/-X are ``edge x (edge - 2*wall)``, and the plates on +/-Y are
    ``(edge - 2*wall) x (edge - 2*wall)``. Each plate is printed with its outer
    face on the bed. Because the +/-Y plates are narrower, their white margin is
    ``(edge - marker)/2 - wall`` in the shortened direction; this is documented in
    ``docs/manufacturing.md``.

Body and inlay are always returned as separate :class:`Part` objects so that a
slicer can assign the white and black filaments independently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import cadquery as cq
import cv2
import numpy as np

from roboted_aruco.config import ConfigError, CubeGeometry, ProductRange
from roboted_aruco.layout import Face, MarkerPlacement, cube_layout
from roboted_aruco.markers import get_dictionary, marker_cells

Material = Literal["white", "black"]

SURFACE_OVERCUT_MM = 0.02  # cutters extend past the surface to avoid coplanar faces


@dataclass(frozen=True)
class Part:
    name: str
    shape: cq.Shape
    material: Material


@dataclass
class Unit:
    """A group of parts that is printed together and placed as one item on the bed.

    ``orientation_normal`` is the outward normal of the face that touches the bed,
    or ``None`` if the unit is printed in its cube pose.
    """

    name: str
    parts: list[Part]
    bed_normal: tuple[float, float, float] | None = None
    marker_ids: tuple[int, ...] = ()

    def oriented_parts(self) -> list[Part]:
        """Parts rotated so the unit sits on the bed (z = 0), with its footprint centred on the origin."""
        out: list[Part] = []
        for part in self.parts:
            shape = part.shape
            if self.bed_normal is not None:
                shape = _rotate_normal_to_bed(shape, np.asarray(self.bed_normal, dtype=float))
            out.append(Part(part.name, shape, part.material))
        return _drop_to_bed(out)


@dataclass
class CubeModel:
    letter: str
    geometry: CubeGeometry
    units: list[Unit]
    marker_ids: tuple[int, ...]

    @property
    def construction(self) -> str:
        return self.geometry.construction

    def volume_mm3(self, material: Material | None = None) -> float:
        total = 0.0
        for unit in self.units:
            for part in unit.parts:
                if material is None or part.material == material:
                    total += float(part.shape.Volume())
        return total

    def mass_estimate_g(self) -> float:
        """Geometric mass of the printed solids at nominal PLA density.

        This counts the shell and inlays only. It ignores slicer infill inside
        any solid region, supports, brim and purge, so it is an estimate, not a
        measured value.
        """
        cm3 = self.volume_mm3() / 1000.0
        return cm3 * self.geometry.density_g_cm3


@dataclass(frozen=True)
class _Box:
    """Rectangle in face coordinates (u to the right, v up), mm."""

    u_mid: float
    v_mid: float
    width_u: float
    height_v: float


def build_cube_model(product: ProductRange, letter: str) -> CubeModel:
    """Build the CAD model for one cube letter using the product's geometry and IDs."""
    geometry = product.geometry
    placements = cube_layout(product, letter)
    dictionary = get_dictionary(geometry.dictionary)
    marker_ids = tuple(p.marker_id for p in placements)

    if geometry.construction == "monolithic":
        unit = _monolithic_unit(geometry, placements, letter, dictionary)
        return CubeModel(letter, geometry, [unit], marker_ids)

    units = [_panel_unit(geometry, placement, letter, dictionary) for placement in placements]
    return CubeModel(letter, geometry, units, marker_ids)


def _monolithic_unit(
    geometry: CubeGeometry, placements: list[MarkerPlacement], letter: str, dictionary: cv2.aruco.Dictionary
) -> Unit:
    edge = geometry.edge_mm
    half = edge / 2.0
    wall = geometry.wall_mm
    outer = cq.Solid.makeBox(edge, edge, edge, pnt=cq.Vector(-half, -half, -half))
    inner = cq.Solid.makeBox(
        edge - 2 * wall,
        edge - 2 * wall,
        edge - 2 * wall,
        pnt=cq.Vector(-half + wall, -half + wall, -half + wall),
    )
    shell = outer.cut(inner)

    cutters: list[cq.Shape] = []
    inlays: list[cq.Shape] = []
    for placement in placements:
        for box in _cell_boxes(geometry, placement, dictionary):
            cutters.append(
                _face_box(placement.face, box, half - geometry.inlay_depth_mm, half + SURFACE_OVERCUT_MM)
            )
            inlays.append(_face_box(placement.face, box, half - geometry.inlay_depth_mm, half))

    body = shell.cut(_fuse_all(cutters)).clean()
    body_solids = body.Solids()
    if len(body_solids) != 1:
        raise RuntimeError(f"cube {letter}: body split into {len(body_solids)} solids")
    return Unit(
        name=f"Cube {letter}",
        parts=[
            Part(f"Cube {letter} - BODY (WHITE)", body_solids[0], "white"),
            Part(f"Cube {letter} - ARUCO INLAYS (BLACK)", _fuse_all(inlays), "black"),
        ],
        bed_normal=(0.0, 0.0, -1.0),
        marker_ids=tuple(p.marker_id for p in placements),
    )


def _panel_unit(
    geometry: CubeGeometry, placement: MarkerPlacement, letter: str, dictionary: cv2.aruco.Dictionary
) -> Unit:
    edge = geometry.edge_mm
    half = edge / 2.0
    wall = geometry.wall_mm
    face = placement.face
    width, height = _plate_outline(geometry, face)
    plate = _face_box(face, _Box(0.0, 0.0, width, height), half - wall, half)
    cells = _cell_boxes(geometry, placement, dictionary)
    cutters = [_face_box(face, c, half - geometry.inlay_depth_mm, half + SURFACE_OVERCUT_MM) for c in cells]
    inlays = [_face_box(face, c, half - geometry.inlay_depth_mm, half) for c in cells]
    body = plate.cut(_fuse_all(cutters)).clean()
    body_solids = body.Solids()
    if len(body_solids) != 1:
        raise RuntimeError(f"panel {face.name} of cube {letter} split into {len(body_solids)} solids")
    tag = f"Cube {letter} - {face.name} panel (ID {placement.marker_id})"
    return Unit(
        name=tag,
        parts=[
            Part(f"{tag} - BODY (WHITE)", body_solids[0], "white"),
            Part(f"{tag} - ARUCO INLAY (BLACK)", _fuse_all(inlays), "black"),
        ],
        bed_normal=face.normal,
        marker_ids=(placement.marker_id,),
    )


def _plate_outline(geometry: CubeGeometry, face: Face) -> tuple[float, float]:
    """Width (along u) and height (along v) of a flat-panel plate for ``face``.

    Rule: each cube edge is owned by exactly one plate. Z plates own all four of
    their edges; X plates take the Y edges; Y plates are shortened on both
    the Z and X sides. The result is a closed box with no overlapping plates.
    """
    edge = geometry.edge_mm
    short = edge - 2 * geometry.wall_mm
    normal_axis = _axis_of(face.normal)

    def extent(axis: int) -> float:
        if axis == 2 and normal_axis != 2:
            return short
        if axis == 0 and normal_axis == 1:
            return short
        return edge

    width = extent(_axis_of(face.u))
    height = extent(_axis_of(face.v))
    if geometry.marker_mm > min(width, height):
        raise ConfigError(f"marker does not fit on the {face.name} plate ({min(width, height)} mm)")
    return width, height


def _axis_of(vector: tuple[float, float, float]) -> int:
    return int(np.argmax(np.abs(np.asarray(vector))))


def _cell_boxes(
    geometry: CubeGeometry, placement: MarkerPlacement, dictionary: cv2.aruco.Dictionary
) -> list[_Box]:
    """One box per horizontal run of black cells (runs keep the solid count low)."""
    cells = marker_cells(dictionary, placement.marker_id)
    cell = geometry.cell_mm
    half_marker = geometry.marker_mm / 2.0
    boxes: list[_Box] = []
    for row in range(cells.shape[0]):
        col = 0
        while col < cells.shape[1]:
            if not cells[row, col]:
                col += 1
                continue
            start = col
            while col < cells.shape[1] and cells[row, col]:
                col += 1
            u0 = -half_marker + start * cell
            u1 = -half_marker + col * cell
            v1 = half_marker - row * cell
            v0 = half_marker - (row + 1) * cell
            boxes.append(_Box((u0 + u1) / 2, (v0 + v1) / 2, u1 - u0, v1 - v0))
    return boxes


def _face_box(face: Face, box: _Box, n_lo: float, n_hi: float) -> cq.Shape:
    """Axis-aligned box spanning ``box`` in the face plane and ``[n_lo, n_hi]`` along the normal."""
    u, v, n = face.u_arr(), face.v_arr(), face.n_arr()
    centre = n * ((n_lo + n_hi) / 2.0) + u * box.u_mid + v * box.v_mid
    size = np.abs(u) * box.width_u + np.abs(v) * box.height_v + np.abs(n) * (n_hi - n_lo)
    corner = centre - size / 2.0
    return cq.Solid.makeBox(
        float(size[0]), float(size[1]), float(size[2]), pnt=cq.Vector(*map(float, corner))
    )


def _fuse_all(shapes: list[cq.Shape]) -> cq.Shape:
    if not shapes:
        raise RuntimeError("no inlay cells to fuse")
    fused = shapes[0].fuse(*shapes[1:]) if len(shapes) > 1 else shapes[0]
    return fused.clean()


def _rotate_normal_to_bed(shape: cq.Shape, normal: np.ndarray) -> cq.Shape:
    """Rotate so the outward ``normal`` points down (-Z)."""
    target = np.array([0.0, 0.0, -1.0])
    axis = np.cross(normal, target)
    norm = np.linalg.norm(axis)
    if norm < 1e-9:
        if float(np.dot(normal, target)) > 0:
            return shape
        # Normal is +Z: flip about X.
        return shape.rotate(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), 180.0)
    angle = math.degrees(math.acos(float(np.clip(np.dot(normal, target), -1.0, 1.0))))
    return shape.rotate(cq.Vector(0, 0, 0), cq.Vector(*map(float, axis / norm)), angle)


def _drop_to_bed(parts: list[Part]) -> list[Part]:
    """Translate so the lowest point is at z = 0 and the footprint is centred on x = y = 0."""
    lows = [p.shape.BoundingBox() for p in parts]
    zmin = min(b.zmin for b in lows)
    xc = (min(b.xmin for b in lows) + max(b.xmax for b in lows)) / 2.0
    yc = (min(b.ymin for b in lows) + max(b.ymax for b in lows)) / 2.0
    shift = cq.Vector(-xc, -yc, -zmin)
    return [Part(p.name, p.shape.moved(cq.Location(shift)), p.material) for p in parts]


def footprint_mm(unit: Unit) -> tuple[float, float]:
    """Footprint of a unit after orientation, in mm."""
    parts = unit.oriented_parts()
    xs = [p.shape.BoundingBox() for p in parts]
    width = max(b.xmax for b in xs) - min(b.xmin for b in xs)
    depth = max(b.ymax for b in xs) - min(b.ymin for b in xs)
    return float(width), float(depth)
