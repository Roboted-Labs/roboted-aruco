"""Rotation conversions and the pose record used by the tracker and recorder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

Status = Literal["tracked", "ambiguous", "rejected", "held", "lost"]


def rotation_matrix_from_rvec(rvec: NDArray[np.float64]) -> NDArray[np.float64]:
    matrix, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return np.asarray(matrix, dtype=np.float64)


def rvec_from_rotation_matrix(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    rvec, _ = cv2.Rodrigues(np.asarray(matrix, dtype=np.float64))
    return np.asarray(rvec, dtype=np.float64).reshape(3)


def quaternion_from_matrix(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Unit quaternion (x, y, z, w) with w >= 0, using Shepperd's method for stability."""
    m = np.asarray(matrix, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    quat = np.array([x, y, z, w], dtype=np.float64)
    quat /= np.linalg.norm(quat)
    if quat[3] < 0:
        quat = -quat
    return quat


def matrix_from_quaternion(quat: NDArray[np.float64]) -> NDArray[np.float64]:
    x, y, z, w = np.asarray(quat, dtype=np.float64) / np.linalg.norm(quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@dataclass
class TrackSample:
    """One cube's state in one frame. ``translation_m`` is the cube origin in the camera frame."""

    timestamp_s: float
    frame_index: int
    cube_id: str
    status: Status
    valid: bool
    visible_markers: int
    marker_ids: tuple[int, ...]
    reprojection_rms_px: float | None
    translation_m: NDArray[np.float64] | None
    rotation_matrix: NDArray[np.float64] | None
    quaternion_xyzw: NDArray[np.float64] | None
    rvec: NDArray[np.float64] | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation. Pose fields are None when no pose is available."""
        data = asdict(self)
        data.pop("rvec")
        data["marker_ids"] = list(self.marker_ids)
        data["translation_m"] = _listify(self.translation_m)
        data["rotation_matrix"] = _listify(self.rotation_matrix)
        data["quaternion_xyzw"] = _listify(self.quaternion_xyzw)
        data["pose_kind"] = "estimate"  # never labelled as ground truth
        return data


def _listify(value: NDArray[np.float64] | None) -> list[Any] | None:
    return None if value is None else np.asarray(value, dtype=float).tolist()
