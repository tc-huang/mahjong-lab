# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy==2.5.3", "opencv-python==4.13.0.92"]
# ///
"""Calibrate a webcam's intrinsics with a printed chessboard.

The lightbox's cameras render 640 x 480 through distortion-free pinholes whose
lenses are estimates (assets/scenes/lightbox/README.md, "Cameras"). This
measures a real camera at that resolution, for scripts/real/compare_camera.py and
for checking the scene's lenses.

Usage:
    uv run scripts/real/calibrate_camera.py pattern outputs/chessboard.svg
    uv run scripts/real/calibrate_camera.py capture --camera 0 \
        --out outputs/camera_calib/side_cam
    uv run scripts/real/calibrate_camera.py solve outputs/camera_calib/side_cam \
        --square-mm 24.0

pattern writes an A4 page to print at 100 % scale; measure a square of the
print and pass that to solve. capture shows the camera with the board's
corners and every saved view's corners; Space saves the frame once the board
is found, q quits and solves. solve writes intrinsics.json next to the frames.
"""

import argparse
import json
import math
import os
from pathlib import Path

# On macOS, OpenCV's OpenCL path fails and logs errors on every run; nothing
# here needs it. It is read when cv2 loads.
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")

import cv2
import numpy as np

WIDTH, HEIGHT = 640, 480
# Squares across and down; an even by odd count gives a 9 x 6 corner grid.
COLS, ROWS = 10, 7
SQUARE_MM = 24.0
A4_MM = (297.0, 210.0)
MIN_VIEWS = 10
WINDOW = "calibrate_camera"
DETECT_FLAGS = (
    cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
)
# Live preview only; the saved frame is detected again with DETECT_FLAGS.
PREVIEW_FLAGS = cv2.CALIB_CB_NORMALIZE_IMAGE


def open_camera(index: int) -> cv2.VideoCapture:
    """The camera at index, delivering WIDTH x HEIGHT frames."""
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"camera {index} gave no frame")
    if frame.shape[:2] != (HEIGHT, WIDTH):
        raise SystemExit(
            f"camera {index} gives {frame.shape[1]} x {frame.shape[0]}, "
            f"not {WIDTH} x {HEIGHT}"
        )
    return cap


def inner_corners(cols: int, rows: int) -> tuple[int, int]:
    return cols - 1, rows - 1


def find_corners(gray: np.ndarray, inner: tuple[int, int], flags=DETECT_FLAGS):
    found, corners = cv2.findChessboardCornersSB(gray, inner, flags=flags)
    return corners if found else None


def write_pattern(path: Path, cols: int, rows: int, square_mm: float) -> None:
    page_w, page_h = A4_MM
    board_w, board_h = cols * square_mm, rows * square_mm
    if board_w > page_w - 20 or board_h > page_h - 20:
        raise SystemExit(f"{board_w} x {board_h} mm does not fit A4 with margins")
    x0, y0 = (page_w - board_w) / 2, (page_h - board_h) / 2
    squares = "".join(
        f'<rect x="{x0 + c * square_mm:.3f}" y="{y0 + r * square_mm:.3f}" '
        f'width="{square_mm}" height="{square_mm}"/>'
        for r in range(rows)
        for c in range(cols)
        if (r + c) % 2 == 0
    )
    inner = inner_corners(cols, rows)
    caption = (
        f"{cols} x {rows} squares of {square_mm:g} mm, {inner[0]} x {inner[1]} "
        "inner corners. Print at 100 % scale, then measure a square."
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{page_w}mm" height="{page_h}mm" viewBox="0 0 {page_w} {page_h}">'
        '<rect width="100%" height="100%" fill="white"/>'
        f'<g fill="black">{squares}</g>'
        f'<text x="{page_w / 2}" y="{y0 + board_h + 8:.3f}" font-size="3.5" '
        f'font-family="sans-serif" text-anchor="middle">{caption}</text>'
        "</svg>\n"
    )
    print(f"wrote {path}: {caption}")


def capture(camera: int, out: Path, inner: tuple[int, int]) -> int:
    """Save frames that show the board to out; returns how many are there."""
    out.mkdir(parents=True, exist_ok=True)
    coverage = np.zeros((HEIGHT, WIDTH), np.uint8)
    saved = sorted(out.glob("*.png"))
    for path in saved:
        corners = find_corners(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), inner)
        if corners is not None:
            mark_coverage(coverage, corners)
    count = len(saved)
    cap = open_camera(camera)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("camera stopped giving frames")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners = find_corners(gray, inner, PREVIEW_FLAGS)
            view = frame.copy()
            view[coverage > 0] = (0, 200, 255)
            if corners is not None:
                cv2.drawChessboardCorners(view, inner, corners, True)
            status = f"{count} saved   Space: save   q: solve"
            cv2.putText(
                view, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3
            )
            cv2.putText(
                view, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255)
            )
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and corners is not None:
                full = find_corners(gray, inner)
                if full is None:
                    print("not saved: the board was not found at full accuracy")
                    continue
                cv2.imwrite(str(out / f"{count:03d}.png"), frame)
                count += 1
                mark_coverage(coverage, full)
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return count


def mark_coverage(coverage: np.ndarray, corners: np.ndarray) -> None:
    for x, y in corners.reshape(-1, 2):
        cv2.circle(coverage, (round(x), round(y)), 3, 255, -1)


def solve(directory: Path, inner: tuple[int, int], square_mm: float, free_k3: bool):
    board = np.zeros((inner[0] * inner[1], 3), np.float32)
    board[:, :2] = np.mgrid[0 : inner[0], 0 : inner[1]].T.reshape(-1, 2)
    board *= square_mm / 1000
    names, image_points = [], []
    for path in sorted(directory.glob("*.png")):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray.shape != (HEIGHT, WIDTH):
            raise SystemExit(f"{path} is {gray.shape[1]} x {gray.shape[0]}")
        corners = find_corners(gray, inner)
        if corners is None:
            print(f"skipped {path.name}: board not found")
            continue
        names.append(path.name)
        image_points.append(corners)
    if len(image_points) < MIN_VIEWS:
        raise SystemExit(f"{len(image_points)} views with the board; need {MIN_VIEWS}")
    # A few views of a flat board barely constrain k3, and a free k3 can bend
    # the image corners the board never reached.
    flags = 0 if free_k3 else cv2.CALIB_FIX_K3
    rms, K, dist, _, _, std_intrinsics, _, per_view = cv2.calibrateCameraExtended(
        [board] * len(image_points),
        image_points,
        (WIDTH, HEIGHT),
        None,
        None,
        flags=flags,
    )
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    result = {
        "image_size": [WIDTH, HEIGHT],
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.ravel().tolist(),
        "rms_px": rms,
        "std_fx_fy_cx_cy_px": std_intrinsics.ravel()[:4].tolist(),
        "hfov_deg": math.degrees(2 * math.atan(WIDTH / (2 * fx))),
        "vfov_deg": math.degrees(2 * math.atan(HEIGHT / (2 * fy))),
        "pattern": {"inner_corners": list(inner), "square_mm": square_mm},
        "fix_k3": not free_k3,
        "view_rms_px": dict(zip(names, per_view.ravel().tolist(), strict=True)),
    }
    path = directory / "intrinsics.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    std = result["std_fx_fy_cx_cy_px"]
    print(f"{len(names)} views, RMS reprojection error {rms:.3f} px")
    print(f"fx {fx:.1f} ± {std[0]:.1f}  fy {fy:.1f} ± {std[1]:.1f} px")
    print(f"cx {cx:.1f} ± {std[2]:.1f}  cy {cy:.1f} ± {std[3]:.1f} px")
    print(f"FOV {result['hfov_deg']:.1f} x {result['vfov_deg']:.1f} deg (pinhole)")
    print(f"dist (k1 k2 p1 p2 k3) {np.array2string(dist.ravel(), precision=4)}")
    worst = sorted(result["view_rms_px"].items(), key=lambda kv: -kv[1])[:3]
    print("worst views: " + ", ".join(f"{n} {e:.3f} px" for n, e in worst))
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cols", type=int, default=COLS, help="squares across")
    parser.add_argument("--rows", type=int, default=ROWS, help="squares down")
    sub = parser.add_subparsers(dest="command", required=True)
    pattern = sub.add_parser("pattern", help="write the chessboard as an A4 SVG")
    pattern.add_argument("out", type=Path)
    pattern.add_argument("--square-mm", type=float, default=SQUARE_MM)
    cap = sub.add_parser("capture", help="save views of the board, then solve")
    cap.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    cap.add_argument("--out", type=Path, required=True)
    cap.add_argument("--square-mm", type=float, default=SQUARE_MM)
    cap.add_argument("--free-k3", action="store_true")
    sol = sub.add_parser("solve", help="calibrate from saved views")
    sol.add_argument("directory", type=Path)
    sol.add_argument("--square-mm", type=float, default=SQUARE_MM)
    sol.add_argument("--free-k3", action="store_true")
    args = parser.parse_args()

    inner = inner_corners(args.cols, args.rows)
    if args.command == "pattern":
        write_pattern(args.out, args.cols, args.rows, args.square_mm)
    elif args.command == "capture":
        if capture(args.camera, args.out, inner) >= MIN_VIEWS:
            solve(args.out, inner, args.square_mm, args.free_k3)
        else:
            print(f"fewer than {MIN_VIEWS} views saved; not solving")
    else:
        solve(args.directory, inner, args.square_mm, args.free_k3)


if __name__ == "__main__":
    main()
