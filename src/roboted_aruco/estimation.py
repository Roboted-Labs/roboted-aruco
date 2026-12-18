"""6-DoF pose of a cube from the ArUco markers visible on its faces.

* One marker: planar IPPE gives up to two solutions. The better one is kept, and
  the pose is flagged ``ambiguous`` when the other is nearly as good.
* Two or more markers: markers on different faces are not coplanar, so the
  pose is unique. A RANSAC PnP rejects bad corners (partial occlusion, motion
  blur), and the inliers are refined with Levenberg-Marquardt.

Results are estimates from a calibrated camera. They are not ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from roboted_aruco.layout import MarkerPlacement
from roboted_aruco.pose import (
    quaternion_from_matrix,
    rotation_matrix_from_rvec,
)

AMBIGUITY_RATIO = 1.5


@dataclass(frozen=True)
class MarkerDetection:
    marker_id: int
    corners_px: NDArray[np.float64]  # (4, 2), OpenCV order TL, TR, BR, BL


@dataclass(frozen=True)
class CubeEstimate:
    cube_id: str
    marker_ids: tuple[int, ...]
    inlier_markers: tuple[int, ...]
    rvec: NDArray[np.float64]
    tvec_m: NDArray[np.float64]
    rotation_matrix: NDArray[np.float64]
    quaternion_xyzw: NDArray[np.float64]
    rms_px: float
    ambiguous: bool
    z_positive: bool


def _project(
    obj: NDArray[np.float64],
    rvec: NDArray[np.float64],
    tvec: NDArray[np.float64],
    K: NDArray[np.float64],
    D: NDArray[np.float64],
) -> NDArray[np.float64]:
    image, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    return np.asarray(image, dtype=np.float64).reshape(-1, 2)


def _rms(projected: NDArray[np.float64], observed: NDArray[np.float64]) -> float:
    residual = projected - observed
    return float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))


def estimate_cube_pose(
    cube_id: str,
    detections: dict[int, NDArray[np.float64]],
    layout: dict[int, MarkerPlacement],
    K: NDArray[np.float64],
    D: NDArray[np.float64],
    *,
    ransac_px: float = 4.0,
    min_corners: int = 4,
) -> CubeEstimate | None:
    """Estimate the cube pose from the detections that belong to ``cube_id``.

    ``detections`` maps marker ID -> corners (4, 2). Markers not in ``layout``
    or belonging to another cube are ignored.
    """
    used = sorted(mid for mid in detections if mid in layout and layout[mid].cube_id == cube_id)
    if not used:
        return None
    obj = np.concatenate([layout[mid].corners_m() for mid in used]).astype(np.float64)
    img = np.concatenate([np.asarray(detections[mid], dtype=np.float64).reshape(4, 2) for mid in used])
    all_ids = tuple(used)
    if len(used) == 1:
        return _single_marker(cube_id, all_ids, obj, img, K, D)
    return _multi_marker(cube_id, all_ids, obj, img, K, D, ransac_px, min_corners)


def _single_marker(
    cube_id: str,
    marker_ids: tuple[int, ...],
    obj: NDArray[np.float64],
    img: NDArray[np.float64],
    K: NDArray[np.float64],
    D: NDArray[np.float64],
) -> CubeEstimate | None:
    count, rvecs, tvecs, _errors = cv2.solvePnPGeneric(obj, img, K, D, flags=cv2.SOLVEPNP_IPPE)
    candidates = []
    for rvec, tvec in zip(rvecs, tvecs, strict=False):
        rvec = np.asarray(rvec, dtype=np.float64).reshape(3)
        tvec = np.asarray(tvec, dtype=np.float64).reshape(3)
        if tvec[2] <= 0:
            continue
        candidates.append((_rms(_project(obj, rvec, tvec, K, D), img), rvec, tvec))
    if count == 0 or not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    best_rms, rvec, tvec = candidates[0]
    ambiguous = len(candidates) > 1 and candidates[1][0] <= max(best_rms * AMBIGUITY_RATIO, best_rms + 0.5)
    return _build(cube_id, marker_ids, marker_ids, rvec, tvec, best_rms, ambiguous)


def _multi_marker(
    cube_id: str,
    marker_ids: tuple[int, ...],
    obj: NDArray[np.float64],
    img: NDArray[np.float64],
    K: NDArray[np.float64],
    D: NDArray[np.float64],
    ransac_px: float,
    min_corners: int,
) -> CubeEstimate | None:
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj,
        img,
        K,
        D,
        iterationsCount=200,
        reprojectionError=ransac_px,
        confidence=0.999,
        flags=cv2.SOLVEPNP_SQPNP,
    )
    if not ok or inliers is None:
        return None
    index = np.asarray(inliers).reshape(-1)
    if len(index) < min_corners:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj[index], img[index], K, D, rvec, tvec)
    rvec = np.asarray(rvec, dtype=np.float64).reshape(3)
    tvec = np.asarray(tvec, dtype=np.float64).reshape(3)
    rms = _rms(_project(obj[index], rvec, tvec, K, D), img[index])
    inlier_ids = tuple(sorted({marker_ids[i // 4] for i in index}))
    return _build(cube_id, marker_ids, inlier_ids, rvec, tvec, rms, ambiguous=False)


def _build(
    cube_id: str,
    marker_ids: tuple[int, ...],
    inlier_ids: tuple[int, ...],
    rvec: NDArray[np.float64],
    tvec: NDArray[np.float64],
    rms: float,
    ambiguous: bool,
) -> CubeEstimate:
    matrix = rotation_matrix_from_rvec(rvec)
    return CubeEstimate(
        cube_id=cube_id,
        marker_ids=marker_ids,
        inlier_markers=inlier_ids,
        rvec=rvec,
        tvec_m=tvec,
        rotation_matrix=matrix,
        quaternion_xyzw=quaternion_from_matrix(matrix),
        rms_px=rms,
        ambiguous=ambiguous,
        z_positive=bool(tvec[2] > 0),
    )
