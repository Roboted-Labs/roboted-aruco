"""Pick-and-place evaluation from logged trials.

The trial CSV has one row per attempt:
``trial_id, target_x_m, target_y_m, target_z_m, achieved_x_m, achieved_y_m, achieved_z_m, grasped``

Targets and achieved positions must be in the same frame (normally the robot base
frame, after :mod:`roboted_aruco.transforms`). ``grasped`` is 1/0 or true/false.
Results describe the tested setup only; they do not establish a general accuracy.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from roboted_aruco.config import ConfigError

REQUIRED = [
    "trial_id",
    "target_x_m",
    "target_y_m",
    "target_z_m",
    "achieved_x_m",
    "achieved_y_m",
    "achieved_z_m",
    "grasped",
]


@dataclass(frozen=True)
class Trial:
    trial_id: str
    target_m: np.ndarray
    achieved_m: np.ndarray
    grasped: bool

    @property
    def error_m(self) -> float:
        return float(np.linalg.norm(self.achieved_m - self.target_m))


@dataclass(frozen=True)
class Summary:
    trials: int
    grasp_success_rate: float
    placement_success_rate: float
    tolerance_m: float
    mean_error_m: float
    median_error_m: float
    p95_error_m: float
    max_error_m: float

    def as_text(self) -> str:
        return "\n".join(
            [
                f"trials: {self.trials}",
                f"grasp success: {self.grasp_success_rate:.1%}",
                f"placement within {self.tolerance_m * 1000:.1f} mm: {self.placement_success_rate:.1%}",
                f"placement error mean {self.mean_error_m * 1000:.1f} mm, "
                f"median {self.median_error_m * 1000:.1f} mm, "
                f"p95 {self.p95_error_m * 1000:.1f} mm, max {self.max_error_m * 1000:.1f} mm",
            ]
        )


def load_trials(path: Path) -> list[Trial]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise ConfigError(f"{path} is missing columns: {missing}")
        trials = []
        for row in reader:
            grasped = str(row["grasped"]).strip().lower() in ("1", "true", "yes")
            trials.append(
                Trial(
                    row["trial_id"],
                    np.array([float(row["target_x_m"]), float(row["target_y_m"]), float(row["target_z_m"])]),
                    np.array(
                        [float(row["achieved_x_m"]), float(row["achieved_y_m"]), float(row["achieved_z_m"])]
                    ),
                    grasped,
                )
            )
    if not trials:
        raise ConfigError(f"{path} contains no trials")
    return trials


def summarise(trials: list[Trial], tolerance_m: float = 0.01) -> Summary:
    if not trials:
        raise ConfigError("no trials to summarise")
    errors = np.array([t.error_m for t in trials])
    grasped = np.array([t.grasped for t in trials])
    return Summary(
        trials=len(trials),
        grasp_success_rate=float(grasped.mean()),
        placement_success_rate=float(np.mean(errors <= tolerance_m)),
        tolerance_m=tolerance_m,
        mean_error_m=float(errors.mean()),
        median_error_m=float(np.median(errors)),
        p95_error_m=float(np.percentile(errors, 95)),
        max_error_m=float(errors.max()),
    )
