"""Timestamped CSV and JSON Lines recording of cube pose samples.

Each row is one cube in one frame. Files are flushed every frame, so a crash does not
lose the session. ``pose_kind`` is always ``estimate``; these values are not ground truth.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO

import numpy as np

from roboted_aruco.pose import TrackSample

CSV_COLUMNS = [
    "timestamp_utc",
    "timestamp_s",
    "frame_index",
    "cube_id",
    "status",
    "valid",
    "visible_markers",
    "marker_ids",
    "reprojection_rms_px",
    "tx_m",
    "ty_m",
    "tz_m",
    "qx",
    "qy",
    "qz",
    "qw",
    "r00",
    "r01",
    "r02",
    "r10",
    "r11",
    "r12",
    "r20",
    "r21",
    "r22",
]


class PoseRecorder:
    def __init__(
        self, directory: Path, session: str | None = None, metadata: dict[str, Any] | None = None
    ) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.session = session or stamp
        directory.mkdir(parents=True, exist_ok=True)
        self.csv_path = directory / f"poses_{self.session}.csv"
        self.jsonl_path = directory / f"poses_{self.session}.jsonl"
        self._csv_file: TextIO = self.csv_path.open("w", newline="", encoding="utf-8")
        self._json_file: TextIO = self.jsonl_path.open("w", encoding="utf-8")
        self._writer = csv.writer(self._csv_file)
        self._writer.writerow(CSV_COLUMNS)
        self.rows = 0
        if metadata is not None:
            meta_path = directory / f"session_{self.session}.json"
            meta_path.write_text(
                json.dumps({"session": self.session, **metadata}, indent=2), encoding="utf-8"
            )

    def write(self, samples: Sequence[TrackSample]) -> None:
        for sample in samples:
            self._writer.writerow(_csv_row(sample))
            self._json_file.write(json.dumps(sample.to_dict()) + "\n")
            self.rows += 1
        self._csv_file.flush()
        self._json_file.flush()

    def close(self) -> None:
        self._csv_file.close()
        self._json_file.close()

    def __enter__(self) -> PoseRecorder:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()


def _csv_row(sample: TrackSample) -> list[Any]:
    stamp = datetime.fromtimestamp(sample.timestamp_s, tz=timezone.utc).isoformat(timespec="milliseconds")
    translation = _values(sample.translation_m, 3)
    quaternion = _values(sample.quaternion_xyzw, 4)
    matrix = _values(sample.rotation_matrix, 9)
    return [
        stamp,
        f"{sample.timestamp_s:.6f}",
        sample.frame_index,
        sample.cube_id,
        sample.status,
        int(sample.valid),
        sample.visible_markers,
        " ".join(map(str, sample.marker_ids)),
        "" if sample.reprojection_rms_px is None else f"{sample.reprojection_rms_px:.4f}",
        *translation,
        *quaternion,
        *matrix,
    ]


def _values(value: Any, count: int) -> list[str]:
    if value is None:
        return [""] * count
    flat = np.asarray(value, dtype=float).reshape(-1)
    return [f"{v:.9f}" for v in flat]
