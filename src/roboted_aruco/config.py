"""Configuration for cube geometry, marker dictionary and cube-to-ID assignment.

Configuration can be supplied as a JSON file (see ``configs/product_range.json``).
All lengths are millimetres unless a name says otherwise.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

Construction = Literal["monolithic", "flat-panel"]

CUBE_LETTERS = "ABCDEF"
MARKERS_PER_CUBE = 6
DEFAULT_DICTIONARY = "DICT_4X4_50"


class ConfigError(ValueError):
    """Raised when a configuration value is missing, malformed or physically impossible."""


@dataclass(frozen=True)
class CubeGeometry:
    """Physical parameters of one tracking cube.

    The marker occupies the centre of each face. The white margin around it is
    derived as ``(edge - marker) / 2`` so the two can never disagree.
    """

    edge_mm: float = 40.0
    marker_mm: float = 30.0
    wall_mm: float = 2.0
    inlay_depth_mm: float = 0.6
    dictionary: str = DEFAULT_DICTIONARY
    construction: Construction = "monolithic"
    density_g_cm3: float = 1.24  # nominal PLA, used only for the mass estimate

    def __post_init__(self) -> None:
        if self.edge_mm <= 0:
            raise ConfigError(f"edge_mm must be positive, got {self.edge_mm}")
        if not 0 < self.marker_mm < self.edge_mm:
            raise ConfigError(f"marker_mm ({self.marker_mm}) must be between 0 and edge_mm ({self.edge_mm})")
        if self.wall_mm <= 0 or self.wall_mm >= self.edge_mm / 2:
            raise ConfigError(f"wall_mm must be >0 and < edge_mm/2, got {self.wall_mm}")
        if not 0 < self.inlay_depth_mm < self.wall_mm:
            raise ConfigError(
                f"inlay_depth_mm ({self.inlay_depth_mm}) must be >0 and smaller than wall_mm "
                f"({self.wall_mm}) so the inlay does not break through the shell"
            )
        if self.construction not in ("monolithic", "flat-panel"):
            raise ConfigError(f"unknown construction {self.construction!r}")
        if self.construction == "flat-panel" and self.marker_mm > self.edge_mm - 2 * self.wall_mm:
            raise ConfigError(
                "flat-panel construction needs marker_mm <= edge_mm - 2*wall_mm so the marker "
                "fits on the narrowest panel"
            )
        if self.density_g_cm3 <= 0:
            raise ConfigError("density_g_cm3 must be positive")
        _check_dictionary_name(self.dictionary)

    @property
    def margin_mm(self) -> float:
        """White margin between the marker's outer edge and the cube edge (per side)."""
        return (self.edge_mm - self.marker_mm) / 2.0

    @property
    def marker_cells(self) -> int:
        """Cells across the marker including its black border (4x4 dictionary -> 6)."""
        return _dictionary_bits(self.dictionary) + 2

    @property
    def cell_mm(self) -> float:
        return self.marker_mm / self.marker_cells

    def with_overrides(self, **changes: Any) -> CubeGeometry:
        return replace(self, **changes)


@dataclass(frozen=True)
class ProductRange:
    """Geometry plus the marker IDs assigned to each cube letter."""

    geometry: CubeGeometry = field(default_factory=CubeGeometry)
    cube_marker_ids: Mapping[str, tuple[int, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.cube_marker_ids:
            default = {letter: default_marker_ids(letter) for letter in CUBE_LETTERS}
            object.__setattr__(self, "cube_marker_ids", default)
        seen: dict[int, str] = {}
        limit = _dictionary_size(self.geometry.dictionary)
        for letter, ids in self.cube_marker_ids.items():
            if letter not in CUBE_LETTERS:
                raise ConfigError(f"cube letter must be one of {CUBE_LETTERS}, got {letter!r}")
            if len(ids) != MARKERS_PER_CUBE:
                raise ConfigError(f"cube {letter} needs exactly {MARKERS_PER_CUBE} marker IDs")
            if len(set(ids)) != MARKERS_PER_CUBE:
                raise ConfigError(f"cube {letter} marker IDs must be distinct")
            for marker_id in ids:
                if not 0 <= marker_id < limit:
                    raise ConfigError(
                        f"marker ID {marker_id} (cube {letter}) is outside "
                        f"{self.geometry.dictionary} (0..{limit - 1})"
                    )
                if marker_id in seen:
                    raise ConfigError(
                        f"marker ID {marker_id} is used by cube {seen[marker_id]} and cube {letter}"
                    )
                seen[marker_id] = letter

    def ids_for(self, letter: str) -> tuple[int, ...]:
        try:
            return tuple(self.cube_marker_ids[letter])
        except KeyError as exc:
            known = ", ".join(self.letters()) or "none"
            raise ConfigError(
                f"cube {letter!r} is not in the product range (configured cubes: {known})"
            ) from exc

    def letters(self) -> list[str]:
        return sorted(self.cube_marker_ids)


def default_marker_ids(letter: str) -> tuple[int, ...]:
    """Spec assignment: cube A = 0..5, B = 6..11, ..., F = 30..35."""
    index = _cube_index(letter)
    start = index * MARKERS_PER_CUBE
    return tuple(range(start, start + MARKERS_PER_CUBE))


def _cube_index(letter: str) -> int:
    if len(letter) != 1 or letter not in CUBE_LETTERS:
        raise ConfigError(f"cube letter must be one of {CUBE_LETTERS}, got {letter!r}")
    return CUBE_LETTERS.index(letter)


def _check_dictionary_name(name: str) -> None:
    import cv2  # local import keeps the config module importable without OpenCV

    if not name.startswith("DICT_") or not hasattr(cv2.aruco, name):
        raise ConfigError(f"unknown OpenCV ArUco dictionary {name!r}")


def _dictionary_bits(name: str) -> int:
    import cv2

    _check_dictionary_name(name)
    return int(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name)).markerSize)


def _dictionary_size(name: str) -> int:
    import cv2

    _check_dictionary_name(name)
    return int(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name)).bytesList.shape[0])


def load_product_range(path: str | Path | None) -> ProductRange:
    """Load a product range from JSON, or return the built-in default when ``path`` is None."""
    if path is None:
        return ProductRange()
    file = Path(path)
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"configuration file not found: {file}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{file} is not valid JSON: {exc}") from exc
    return product_range_from_dict(data)


def product_range_from_dict(data: Mapping[str, Any]) -> ProductRange:
    geometry_keys = {
        "edge_mm",
        "marker_mm",
        "wall_mm",
        "inlay_depth_mm",
        "dictionary",
        "construction",
        "density_g_cm3",
    }
    unknown = set(data) - geometry_keys - {"cubes", "description"}
    if unknown:
        raise ConfigError(f"unknown configuration keys: {sorted(unknown)}")
    geometry = CubeGeometry(**{k: data[k] for k in geometry_keys if k in data})
    cubes_raw = data.get("cubes", {})
    cubes = {letter: tuple(int(i) for i in ids) for letter, ids in cubes_raw.items()}
    return ProductRange(geometry=geometry, cube_marker_ids=cubes)


def ensure_letters(letters: list[str] | None, product: ProductRange) -> list[str]:
    """Validate requested cube letters against the product range; default to all."""
    if not letters:
        return product.letters()
    for letter in letters:
        product.ids_for(letter)
    return letters
