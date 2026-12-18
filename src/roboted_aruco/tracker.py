"""Multi-cube tracking with validity gating and short-term hold.

Per frame:
1. Detect ArUco markers and keep those belonging to a configured cube.
2. Estimate each cube's pose from its visible markers (see ``estimation``).
3. Classify the result:

   * ``tracked``   - valid pose, reprojection RMS within limit.
   * ``ambiguous`` - single-face pose with a near-equal second solution. Not valid by default.
   * ``rejected``  - pose found but RMS too high or behind the camera. Not valid.
   * ``held``      - no usable pose this frame; the last valid pose is repeated for up to
                     ``hold_frames`` frames and marked not valid.
   * ``lost``      - no usable pose and nothing recent to hold.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from roboted_aruco.config import ProductRange
from roboted_aruco.estimation import CubeEstimate, MarkerDetection, estimate_cube_pose
from roboted_aruco.layout import MarkerPlacement, full_layout
from roboted_aruco.markers import get_dictionary
from roboted_aruco.pose import TrackSample


@dataclass(frozen=True)
class TrackerSettings:
    max_rms_px: float = 2.0
    ransac_px: float = 4.0
    min_corners: int = 4
    hold_frames: int = 10
    accept_ambiguous: bool = False


class CubeTracker:
    def __init__(
        self,
        product: ProductRange,
        letters: list[str] | None,
        camera_matrix: NDArray[np.float64],
        dist_coeffs: NDArray[np.float64],
        settings: TrackerSettings | None = None,
    ) -> None:
        self.product = product
        self.letters = letters or product.letters()
        self.layout: dict[int, MarkerPlacement] = full_layout(product, self.letters)
        self.K = np.asarray(camera_matrix, dtype=np.float64)
        self.D = (
            np.asarray(dist_coeffs, dtype=np.float64).reshape(-1, 1)
            if dist_coeffs is not None
            else np.zeros((5, 1))
        )
        self.settings = settings or TrackerSettings()
        dictionary = get_dictionary(product.geometry.dictionary)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        self._last: dict[str, tuple[TrackSample, int]] = {}

    def detect(self, gray: NDArray[np.uint8]) -> list[MarkerDetection]:
        corners, ids, _rejected = self.detector.detectMarkers(gray)
        if ids is None:
            return []
        return [
            MarkerDetection(int(marker_id), np.asarray(c, dtype=np.float64).reshape(4, 2))
            for c, marker_id in zip(corners, np.asarray(ids).reshape(-1), strict=False)
        ]

    def process(
        self,
        gray: NDArray[np.uint8],
        frame_index: int,
        timestamp_s: float,
    ) -> tuple[list[TrackSample], list[MarkerDetection]]:
        detections = self.detect(gray)
        by_id = {d.marker_id: d.corners_px for d in detections if d.marker_id in self.layout}
        samples = [self._track_cube(letter, by_id, frame_index, timestamp_s) for letter in self.letters]
        return samples, detections

    def _track_cube(
        self, letter: str, by_id: dict[int, NDArray[np.float64]], frame_index: int, timestamp_s: float
    ) -> TrackSample:
        visible = tuple(sorted(mid for mid in by_id if self.layout[mid].cube_id == letter))
        estimate = estimate_cube_pose(
            letter,
            by_id,
            self.layout,
            self.K,
            self.D,
            ransac_px=self.settings.ransac_px,
            min_corners=self.settings.min_corners,
        )
        if estimate is None:
            return self._held_or_lost(letter, visible, frame_index, timestamp_s)
        status, valid = self._classify(estimate)
        sample = _sample(estimate, status, valid, len(visible), visible, frame_index, timestamp_s)
        if valid:
            self._last[letter] = (sample, frame_index)
        return sample

    def _classify(self, estimate: CubeEstimate) -> tuple[str, bool]:
        if not estimate.z_positive or estimate.rms_px > self.settings.max_rms_px:
            return "rejected", False
        if estimate.ambiguous:
            return "ambiguous", self.settings.accept_ambiguous
        return "tracked", True

    def _held_or_lost(
        self, letter: str, visible: tuple[int, ...], frame_index: int, timestamp_s: float
    ) -> TrackSample:
        if letter in self._last:
            last, last_frame = self._last[letter]
            if frame_index - last_frame <= self.settings.hold_frames:
                return TrackSample(
                    timestamp_s=timestamp_s,
                    frame_index=frame_index,
                    cube_id=letter,
                    status="held",
                    valid=False,
                    visible_markers=0,
                    marker_ids=(),
                    reprojection_rms_px=last.reprojection_rms_px,
                    translation_m=last.translation_m,
                    rotation_matrix=last.rotation_matrix,
                    quaternion_xyzw=last.quaternion_xyzw,
                    rvec=last.rvec,
                )
        return TrackSample(
            timestamp_s=timestamp_s,
            frame_index=frame_index,
            cube_id=letter,
            status="lost",
            valid=False,
            visible_markers=len(visible),
            marker_ids=visible,
            reprojection_rms_px=None,
            translation_m=None,
            rotation_matrix=None,
            quaternion_xyzw=None,
        )


def _sample(
    estimate: CubeEstimate,
    status: str,
    valid: bool,
    visible_count: int,
    visible: tuple[int, ...],
    frame_index: int,
    timestamp_s: float,
) -> TrackSample:
    return TrackSample(
        timestamp_s=timestamp_s,
        frame_index=frame_index,
        cube_id=estimate.cube_id,
        status=status,  # type: ignore[arg-type]
        valid=valid,
        visible_markers=visible_count,
        marker_ids=visible,
        reprojection_rms_px=estimate.rms_px,
        translation_m=estimate.tvec_m,
        rotation_matrix=estimate.rotation_matrix,
        quaternion_xyzw=estimate.quaternion_xyzw,
        rvec=estimate.rvec,
    )
