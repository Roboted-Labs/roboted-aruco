"""Command-line interface: ``roboted-aruco <command> --help``.

Commands: generate, markers, calibrate, track, evaluate, fit-transform.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from roboted_aruco import __version__
from roboted_aruco.config import ConfigError, ProductRange, ensure_letters, load_product_range
from roboted_aruco.markers import (
    decode_with_margin,
    export_marker_images,
    get_dictionary,
    minimum_hamming_distance,
)

DEFAULT_CALIBRATION = Path("calibration/camera.json")


def _letters(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [part.strip().upper() for part in value.split(",") if part.strip()]


def _load(args: argparse.Namespace) -> ProductRange:
    product = load_product_range(args.config)
    if getattr(args, "construction", None):
        product = ProductRange(
            geometry=product.geometry.with_overrides(construction=args.construction),
            cube_marker_ids=product.cube_marker_ids,
        )
    return product


def cmd_generate(args: argparse.Namespace) -> int:
    from roboted_aruco.batch import generate_models  # needs the 'cad' extra

    product = _load(args)
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    sets = [s.strip() for s in args.sets.split(",") if s.strip()] if args.sets else []
    written = generate_models(
        product,
        Path(args.out),
        letters=_letters(args.cubes),
        formats=formats,
        sets=sets,
        bed_mm=args.bed,
        gap_mm=args.gap,
    )
    for path in written:
        print(path)
    print(f"{len(written)} files written ({product.geometry.construction}, {product.geometry.dictionary})")
    return 0


def cmd_markers(args: argparse.Namespace) -> int:
    product = _load(args)
    letters = ensure_letters(_letters(args.cubes), product)
    ids = [mid for letter in letters for mid in product.ids_for(letter)]
    dictionary = get_dictionary(product.geometry.dictionary)
    paths = export_marker_images(product.geometry.dictionary, ids, Path(args.out))
    failures = [mid for mid in ids if decode_with_margin(dictionary, mid) != [mid]]
    print(f"wrote {len(paths)} marker images to {args.out}")
    print(
        f"minimum inter-marker Hamming distance (all 4 rotations): {minimum_hamming_distance(dictionary, ids)}"
    )
    if failures:
        print(f"ERROR: OpenCV did not decode IDs {failures} with a quiet zone", file=sys.stderr)
        return 1
    print("all IDs decode with OpenCV")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from roboted_aruco.calibration import CharucoSpec, calibrate

    spec = CharucoSpec(args.squares_x, args.squares_y, args.square_mm, args.marker_mm, args.dictionary)
    if args.images:
        paths = sorted(
            p for p in Path(args.images).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")
        )
        images = [cv2.imread(str(p)) for p in paths]
        images = [img for img in images if img is not None]
    else:
        from roboted_aruco.calibration import detect_charuco
        from roboted_aruco.camera import open_camera

        capture = open_camera(args.camera, args.width, args.height)
        images = []
        print("Press SPACE to keep a view, Q to finish (aim for 15+ views with tilt and corners covered).")
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                preview = frame.copy()
                found = detect_charuco(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), spec)
                cv2.putText(
                    preview,
                    f"views: {len(images)}  corners: {0 if found is None else len(found[0])}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("calibrate", preview)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    images.append(frame)
                elif key == ord("q"):
                    break
        finally:
            capture.release()
            cv2.destroyAllWindows()
    try:
        result = calibrate(images, spec)
    except ValueError as exc:
        print(f"calibration failed: {exc}", file=sys.stderr)
        return 1
    result.save(Path(args.output))
    print(f"RMS reprojection error {result.rms_px:.3f} px over {result.views_used} views -> {args.output}")
    print(
        f"fx={result.camera_matrix[0, 0]:.2f} fy={result.camera_matrix[1, 1]:.2f} cx={result.camera_matrix[0, 2]:.2f} cy={result.camera_matrix[1, 2]:.2f}"
    )
    if result.rms_px > 1.0:
        print("warning: RMS above 1 px; check board flatness, square size and focus.", file=sys.stderr)
    return 0


def cmd_track(args: argparse.Namespace) -> int:
    from roboted_aruco.calibration import CalibrationResult
    from roboted_aruco.camera import frames, open_camera
    from roboted_aruco.overlay import draw_tracking
    from roboted_aruco.recording import PoseRecorder
    from roboted_aruco.tracker import CubeTracker, TrackerSettings

    product = _load(args)
    calibration = CalibrationResult.load(Path(args.calibration))
    letters = ensure_letters(_letters(args.cubes), product)
    settings = TrackerSettings(
        max_rms_px=args.max_rms, hold_frames=args.hold_frames, accept_ambiguous=args.accept_ambiguous
    )
    tracker = CubeTracker(product, letters, calibration.camera_matrix, calibration.dist_coeffs, settings)
    source: int | str = args.video if args.video else args.camera
    capture = open_camera(source, args.width, args.height, args.fps)
    recorder = None
    if args.record:
        recorder = PoseRecorder(
            Path(args.record),
            metadata={
                "cubes": letters,
                "construction": product.geometry.construction,
                "dictionary": product.geometry.dictionary,
                "calibration": args.calibration,
                "note": "Estimated poses; not verified ground truth.",
            },
        )
    frame_count = 0
    try:
        for frame, timestamp in frames(capture):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            samples, detections = tracker.process(gray, frame_count, timestamp)
            if recorder is not None:
                recorder.write(samples)
            if args.show:
                drawn = draw_tracking(
                    frame,
                    detections,
                    samples,
                    calibration.camera_matrix,
                    calibration.dist_coeffs,
                    product.geometry,
                )
                cv2.imshow("roboted-aruco", drawn)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_count += 1
            if args.max_frames and frame_count >= args.max_frames:
                break
    finally:
        capture.release()
        if recorder is not None:
            recorder.close()
        cv2.destroyAllWindows()
    print(f"processed {frame_count} frames" + (f", {recorder.rows} rows recorded" if recorder else ""))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from roboted_aruco.evaluation import load_trials, summarise

    summary = summarise(load_trials(Path(args.trials)), tolerance_m=args.tolerance_mm / 1000.0)
    print(summary.as_text())
    return 0


def cmd_fit_transform(args: argparse.Namespace) -> int:
    from roboted_aruco.transforms import CameraToRobot, estimate_rigid_transform

    source = _read_points(Path(args.source))
    destination = _read_points(Path(args.destination))
    fit = estimate_rigid_transform(source, destination)
    result = CameraToRobot(
        fit.transform, "kabsch-point-pairs", fit.rms_residual_m, fit.points, validated=False
    )
    result.save(Path(args.output))
    print(
        f"fit from {fit.points} point pairs: RMS residual {fit.rms_residual_m * 1000:.2f} mm, "
        f"max {fit.max_residual_m * 1000:.2f} mm -> {args.output}"
    )
    print("validated: false (check with held-out points before use)")
    return 0


def _read_points(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [[float(row["x"]), float(row["y"]), float(row["z"])] for row in csv.DictReader(handle)]
    if not rows:
        raise ConfigError(f"{path} has no rows")
    return np.asarray(rows, dtype=float)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="roboted-aruco", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", help="product range JSON (default: built-in A-F range)")
        p.add_argument("--cubes", help="comma-separated cube letters, e.g. A,B,C")

    p = sub.add_parser("generate", help="generate 3MF/STEP/STL/JSON for cubes and sets (needs cadquery)")
    common(p)
    p.add_argument("--out", default="models", help="output directory")
    p.add_argument("--construction", choices=["monolithic", "flat-panel"])
    p.add_argument("--formats", default="3mf,step,stl,json")
    p.add_argument("--sets", default="three,six", help="sets to build: three, six, or empty")
    p.add_argument("--bed", type=float, default=256.0)
    p.add_argument("--gap", type=float, default=10.0)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("markers", help="export marker PNGs and verify they decode")
    common(p)
    p.add_argument("--out", default="markers")
    p.set_defaults(func=cmd_markers)

    p = sub.add_parser("calibrate", help="calibrate the camera with a ChArUco board")
    p.add_argument("--images", help="folder of board photos; omit to use a live camera")
    p.add_argument("--camera", default=0, type=int)
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--squares-x", type=int, default=7)
    p.add_argument("--squares-y", type=int, default=5)
    p.add_argument("--square-mm", type=float, default=30.0)
    p.add_argument("--marker-mm", type=float, default=22.0)
    p.add_argument("--dictionary", default="DICT_4X4_50")
    p.add_argument("--output", default=str(DEFAULT_CALIBRATION))
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("track", help="track cubes from a camera or video file")
    common(p)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", default=0, type=int)
    src.add_argument("--video")
    p.add_argument("--calibration", default=str(DEFAULT_CALIBRATION))
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--fps", type=float)
    p.add_argument("--record", help="directory for CSV/JSONL pose files")
    p.add_argument("--show", action="store_true", help="show overlays (press q to quit)")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--max-rms", type=float, default=2.0)
    p.add_argument("--hold-frames", type=int, default=10)
    p.add_argument("--accept-ambiguous", action="store_true")
    p.set_defaults(func=cmd_track)

    p = sub.add_parser("evaluate", help="summarise a pick-and-place trial CSV")
    p.add_argument("trials")
    p.add_argument("--tolerance-mm", type=float, default=10.0)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("fit-transform", help="fit camera-to-robot transform from x,y,z point CSVs")
    p.add_argument("--source", required=True, help="CSV with x,y,z in camera frame (metres)")
    p.add_argument("--destination", required=True, help="CSV with x,y,z in robot frame (metres)")
    p.add_argument("--output", default="calibration/camera_to_robot.json")
    p.set_defaults(func=cmd_fit_transform)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ConfigError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
