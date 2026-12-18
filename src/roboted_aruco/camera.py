"""Opening ordinary USB/UVC cameras (including RobotEd's GC2053) through OpenCV."""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np
from numpy.typing import NDArray


def open_camera(
    source: int | str = 0, width: int | None = None, height: int | None = None, fps: float | None = None
) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(source, cv2.CAP_DSHOW) if isinstance(source, int) else cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"could not open camera {source!r}. Check that it is connected, that no other program "
            "is using it, and try another index (0, 1, 2 ...)."
        )
    if width:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fps:
        capture.set(cv2.CAP_PROP_FPS, fps)
    return capture


def frames(capture: cv2.VideoCapture) -> Iterator[tuple[NDArray[np.uint8], float]]:
    """Yield ``(bgr_frame, timestamp_s)`` until the stream ends."""
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        yield frame, cv2.getTickCount() / cv2.getTickFrequency()
