"""Batch generation of single cubes, three-cube sets and six-cube sets.

Items are shelf-packed onto print beds (default 256 x 256 mm, 10 mm gaps). A set
that does not fit one bed is split into several plates, named ``_plate-N``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cadquery as cq

from roboted_aruco.config import ProductRange, ensure_letters
from roboted_aruco.export import meshes_from_parts, write_3mf, write_step, write_stl
from roboted_aruco.geometry import CubeModel, Part, Unit, build_cube_model, footprint_mm
from roboted_aruco.metadata import cube_metadata, write_metadata

DEFAULT_BED_MM = 256.0
DEFAULT_GAP_MM = 10.0
ALL_FORMATS = ("3mf", "step", "stl", "json")
SET_PLANS: dict[str, str] = {"three": "ABC", "six": "ABCDEF"}


@dataclass
class PlateItem:
    unit: Unit
    x_mm: float
    y_mm: float


@dataclass
class Plate:
    items: list[PlateItem] = field(default_factory=list)

    def parts(self) -> list[Part]:
        out: list[Part] = []
        for item in self.items:
            offset = cq.Location(cq.Vector(item.x_mm, item.y_mm, 0.0))
            for part in item.unit.oriented_parts():
                out.append(Part(part.name, part.shape.moved(offset), part.material))
        return out


def shelf_pack(
    footprints: Sequence[tuple[float, float]], bed_mm: float = DEFAULT_BED_MM, gap_mm: float = DEFAULT_GAP_MM
) -> list[list[tuple[int, float, float]]]:
    """Place rectangles row by row. Returns plates of ``(index, x_centre, y_centre)``.

    Coordinates are measured from the bed's lower-left corner. A new row starts
    when the current one is full, and a new plate starts when the bed is full.
    """
    plates: list[list[tuple[int, float, float]]] = []
    current: list[tuple[int, float, float]] = []
    x = y = gap_mm
    row_height = 0.0
    for index, (width, height) in enumerate(footprints):
        if width > bed_mm - 2 * gap_mm or height > bed_mm - 2 * gap_mm:
            raise ValueError(f"item {index} ({width:.1f} x {height:.1f} mm) does not fit the bed")
        if x + width + gap_mm > bed_mm:
            x = gap_mm
            y += row_height + gap_mm
            row_height = 0.0
        if y + height + gap_mm > bed_mm:
            plates.append(current)
            current = []
            x = y = gap_mm
            row_height = 0.0
        current.append((index, x + width / 2.0, y + height / 2.0))
        x += width + gap_mm
        row_height = max(row_height, height)
    if current:
        plates.append(current)
    return plates


def plan_plates(units: list[Unit], bed_mm: float, gap_mm: float) -> list[Plate]:
    footprints = [footprint_mm(u) for u in units]
    plates: list[Plate] = []
    for placed in shelf_pack(footprints, bed_mm, gap_mm):
        plate = Plate()
        for index, x, y in placed:
            plate.items.append(PlateItem(units[index], x, y))
        plates.append(plate)
    return plates


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()


def write_plate(plate: Plate, stem: Path, title: str, formats: Sequence[str]) -> list[Path]:
    """Write the requested formats for one plate. ``stem`` is the path without extension."""
    written: list[Path] = []
    parts = plate.parts()
    if "3mf" in formats:
        written.append(write_3mf(stem.with_suffix(".3mf"), meshes_from_parts(parts), title))
    if "step" in formats:
        written.append(write_step(stem.with_suffix(".step"), parts))
    if "stl" in formats:
        for part in parts:
            target = stem.parent / "stl" / f"{stem.name}__{slug(part.name)}.stl"
            written.append(write_stl(target, meshes_from_parts([part])))
    return written


def generate_models(
    product: ProductRange,
    out_dir: Path,
    *,
    letters: list[str] | None = None,
    formats: Sequence[str] = ALL_FORMATS,
    sets: Sequence[str] = ("three", "six"),
    bed_mm: float = DEFAULT_BED_MM,
    gap_mm: float = DEFAULT_GAP_MM,
) -> list[Path]:
    """Generate single-cube files and any requested sets. Returns every file written."""
    unknown_formats = set(formats) - set(ALL_FORMATS)
    if unknown_formats:
        raise ValueError(f"unknown formats: {sorted(unknown_formats)}")
    unknown_sets = set(sets) - set(SET_PLANS)
    if unknown_sets:
        raise ValueError(f"unknown sets: {sorted(unknown_sets)}")
    selected = ensure_letters(letters, product)
    models: dict[str, CubeModel] = {letter: build_cube_model(product, letter) for letter in selected}
    written: list[Path] = []

    single_dir = out_dir / "single"
    for letter in selected:
        model = models[letter]
        stem = single_dir / f"cube-{letter}"
        plates = plan_plates(model.units, bed_mm, gap_mm)
        for index, plate in enumerate(plates, start=1):
            plate_stem = stem if len(plates) == 1 else stem.with_name(f"{stem.name}_plate-{index}")
            written += write_plate(plate, plate_stem, f"RobotEd ArUco cube {letter}", formats)
        if "json" in formats:
            meta = cube_metadata(product, letter, model)
            written.append(write_metadata(stem.with_suffix(".json"), meta))

    for name in sets:
        wanted = SET_PLANS[name]
        if not all(letter in selected for letter in wanted):
            continue
        set_dir = out_dir / f"set-{name}"
        units = [unit for letter in wanted for unit in models[letter].units]
        plates = plan_plates(units, bed_mm, gap_mm)
        stem_base = set_dir / f"set-{name}_{wanted}"
        for index, plate in enumerate(plates, start=1):
            plate_stem = (
                stem_base if len(plates) == 1 else stem_base.with_name(f"{stem_base.name}_plate-{index}")
            )
            written += write_plate(plate, plate_stem, f"RobotEd ArUco set {wanted}", formats)
        if "json" in formats:
            payload = {
                "set": name,
                "cube_ids": list(wanted),
                "plates": len(plates),
                "cubes": [cube_metadata(product, letter, models[letter]) for letter in wanted],
            }
            written.append(write_metadata(set_dir / f"set-{name}_{wanted}.json", payload))
    return written
