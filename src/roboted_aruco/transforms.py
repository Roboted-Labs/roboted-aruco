"""Rigid transforms for camera-to-robot coordinates.

The camera-to-robot extrinsic calibration is established separately (for
example from touching known points with the robot tool). It is not estimated by
the tracker. :func:`estimate_rigid_transform` fits a transform from point pairs
with the Kabsch method and reports the residual, so a poor fit is visible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from roboted_aruco.config import ConfigError
from roboted_aruco.pose import TrackSample

Array = NDArray[np.float64]


def make_transform(rotation: Array, translation: Array) -> Array:
    T = np.eye(4)
    T[:3, :3] = np.asarray(rotation, dtype=float)
    T[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
    return T


def invert(T: Array) -> Array:
    R, t = T[:3, :3], T[:3, 3]
    return make_transform(R.T, -R.T @ t)


def apply(T: Array, points: Array) -> Array:
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    return pts @ T[:3, :3].T + T[:3, 3]


@dataclass(frozen=True)
class RigidFit:
    transform: Array  # 4x4, maps source points to destination points
    rms_residual_m: float
    max_residual_m: float
    points: int


def estimate_rigid_transform(source: Array, destination: Array) -> RigidFit:
    """Least-squares rigid transform (rotation and translation, no scale) via Kabsch.

    Needs at least three non-collinear point pairs. Raises ``ConfigError`` otherwise.
    """
    src = np.asarray(source, dtype=float)
    dst = np.asarray(destination, dtype=float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ConfigError("source and destination must both be (N, 3) arrays")
    if len(src) < 3:
        raise ConfigError("at least three point pairs are required")
    src_c = src.mean(axis=0)
    dst_c = dst.mean(axis=0)
    H = (src - src_c).T @ (dst - dst_c)
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = dst_c - R @ src_c
    T = make_transform(R, t)
    residuals = np.linalg.norm(apply(T, src) - dst, axis=1)
    if np.linalg.matrix_rank(src - src_c) < 2:
        raise ConfigError("points are collinear; the rotation is not determined")
    return RigidFit(T, float(np.sqrt(np.mean(residuals**2))), float(residuals.max()), len(src))


def cube_position_in_robot(T_robot_camera: Array, sample: TrackSample) -> Array | None:
    """Cube origin in robot coordinates, or None when the sample has no pose."""
    if sample.translation_m is None:
        return None
    return apply(T_robot_camera, sample.translation_m)[0]


def cube_pose_in_robot(T_robot_camera: Array, sample: TrackSample) -> Array | None:
    if sample.translation_m is None or sample.rotation_matrix is None:
        return None
    T_camera_cube = make_transform(sample.rotation_matrix, sample.translation_m)
    return T_robot_camera @ T_camera_cube


@dataclass(frozen=True)
class CameraToRobot:
    transform: Array
    method: str
    rms_residual_m: float | None
    points_used: int | None
    validated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "roboted-aruco/camera-to-robot/1",
            "T_robot_camera": self.transform.tolist(),
            "method": self.method,
            "rms_residual_m": self.rms_residual_m,
            "points_used": self.points_used,
            "validated": self.validated,
            "note": "Extrinsic calibration is established separately; check residuals and a held-out point.",
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> CameraToRobot:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            raise ConfigError(f"cannot read camera-to-robot file {path}: {exc}") from exc
        T = np.asarray(data["T_robot_camera"], dtype=float)
        if T.shape != (4, 4):
            raise ConfigError("T_robot_camera must be 4x4")
        return cls(
            T,
            data.get("method", "unknown"),
            data.get("rms_residual_m"),
            data.get("points_used"),
            bool(data.get("validated", False)),
        )
