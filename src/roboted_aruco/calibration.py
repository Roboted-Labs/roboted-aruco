"""Camera intrinsic calibration from ChArUco board views.

OpenCV 5 removed ``calibrateCameraCharuco``, so corners are matched to the board's
3D chessboard points here and passed to :func:`cv2.calibrateCamera`.
Calibration results are stored as JSON. Lengths are in metres, as is standard.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from roboted_aruco.config import ConfigError, _check_dictionary_name

MIN_CORNERS_PER_VIEW = 12
MIN_VIEWS = 8


@dataclass(frozen=True)
class CharucoSpec:
    """Printed ChArUco board. Keep it flat and measure ``square_mm`` after printing."""

    squares_x: int = 7
    squares_y: int = 5
    square_mm: float = 30.0
    marker_mm: float = 22.0
    dictionary: str = "DICT_4X4_50"

    def __post_init__(self) -> None:
        if self.squares_x < 2 or self.squares_y < 2:
            raise ConfigError("a ChArUco board needs at least 2 x 2 squares")
        if not 0 < self.marker_mm < self.square_mm:
            raise ConfigError("marker_mm must be smaller than square_mm")
        _check_dictionary_name(self.dictionary)

    def board(self) -> cv2.aruco.CharucoBoard:
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        return cv2.aruco.CharucoBoard(
            (self.squares_x, self.squares_y),
            self.square_mm / 1000.0,
            self.marker_mm / 1000.0,
            dictionary,
        )


@dataclass
class CalibrationResult:
    camera_matrix: NDArray[np.float64]
    dist_coeffs: NDArray[np.float64]
    image_size: tuple[int, int]
    rms_px: float
    views_used: int
    board: CharucoSpec
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "roboted-aruco/camera-calibration/1",
            "camera_matrix": np.asarray(self.camera_matrix, dtype=float).tolist(),
            "dist_coeffs": np.asarray(self.dist_coeffs, dtype=float).reshape(-1).tolist(),
            "image_size": list(self.image_size),
            "rms_reprojection_px": self.rms_px,
            "views_used": self.views_used,
            "board": {
                "squares_x": self.board.squares_x,
                "squares_y": self.board.squares_y,
                "square_mm": self.board.square_mm,
                "marker_mm": self.board.marker_mm,
                "dictionary": self.board.dictionary,
            },
            "created_utc": self.created_utc,
            "units": {"camera_matrix": "pixels", "translation": "metres (when used with the board)"},
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> CalibrationResult:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ConfigError(f"calibration file not found: {path}") from exc
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{path} is not valid JSON: {exc}") from exc
        board = data["board"]
        return cls(
            camera_matrix=np.asarray(data["camera_matrix"], dtype=np.float64),
            dist_coeffs=np.asarray(data["dist_coeffs"], dtype=np.float64),
            image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
            rms_px=float(data["rms_reprojection_px"]),
            views_used=int(data["views_used"]),
            board=CharucoSpec(**board),
            created_utc=data.get("created_utc", ""),
        )


def detect_charuco(
    gray: NDArray[np.uint8],
    spec: CharucoSpec,
    detector: cv2.aruco.CharucoDetector | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]] | None:
    """Return matched (object points in metres, image points in pixels) or None."""
    if detector is None:
        detector = cv2.aruco.CharucoDetector(spec.board())
    corners, ids, _marker_corners, _marker_ids = detector.detectBoard(gray)
    if ids is None or len(ids) < MIN_CORNERS_PER_VIEW:
        return None
    ids_flat = np.asarray(ids).reshape(-1).astype(int)
    object_points = spec.board().getChessboardCorners()[ids_flat].astype(np.float32)
    image_points = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    return object_points, image_points


def calibrate(
    images: Sequence[NDArray[np.uint8]], spec: CharucoSpec, *, min_views: int = MIN_VIEWS
) -> CalibrationResult:
    """Calibrate the camera from greyscale or BGR views of the board.

    Raises ``ValueError`` with a concrete reason when the data are insufficient.
    """
    if not images:
        raise ValueError("no images supplied for calibration")
    detector = cv2.aruco.CharucoDetector(spec.board())
    object_list: list[NDArray[np.float32]] = []
    image_list: list[NDArray[np.float32]] = []
    size: tuple[int, int] | None = None
    for image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        if size is None:
            size = (int(gray.shape[1]), int(gray.shape[0]))
        elif size != (int(gray.shape[1]), int(gray.shape[0])):
            raise ValueError("all calibration images must have the same resolution")
        found = detect_charuco(gray, spec, detector)
        if found is not None:
            object_list.append(found[0])
            image_list.append(found[1])
    if len(object_list) < min_views:
        raise ValueError(
            f"only {len(object_list)} usable views; at least {min_views} views showing "
            f"{MIN_CORNERS_PER_VIEW}+ board corners each are needed"
        )
    assert size is not None
    rms, matrix, dist, _rvecs, _tvecs = cv2.calibrateCamera(object_list, image_list, size, None, None)
    return CalibrationResult(
        camera_matrix=np.asarray(matrix, dtype=np.float64),
        dist_coeffs=np.asarray(dist, dtype=np.float64),
        image_size=size,
        rms_px=float(rms),
        views_used=len(object_list),
        board=spec,
    )
