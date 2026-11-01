# Copyright 2026 HUANG TZU-CHUN
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "numpy==2.5.3",
#     "opencv-python==4.13.0.92",
#     "pyarrow==25.0.1",
#     "usd-core==26.8",
# ]
# ///
"""Locate the real front_cam from the A4 checkerboard laid on the pad.

v1's front_cam (assets/scenes/mahjong/env.usda) looks at an A4 pad, and the
calibration board of experiments/mahjong, 11 x 8 squares on A4 paper, covers
it exactly. Lay the sheet on the pad, edges on the pad's edges, its long side
across the image. The inner corners then sit at known points of the box, and
solvePnP finds where the real camera stands and points; this prints how far
that is from the simulated camera and draws where the corners should be.

A printer that did not print at 100 % leaves other squares and margins than
the PDF's 20 mm, 38.5 mm left and right and 25 mm top and bottom. Pass the
margins measured on the print, as the camera sees the sheet (left is the
image's left, top the edge toward the arm), from the paper's edge to the
board's outer edge: the squares and the board's place are worked out from
them. --thickness-mm is how far the sheet's face stands above the pad, for a
sheet stuck on a board.

With --intrinsics from scripts/real/calibrate_camera.py, the corners are
undistorted into the simulated lens first; without it the real lens is taken
to be the simulated one. Keys: s saves the view to --snapshots, q quits.

Usage:
    uv run scripts/real/locate_front_cam.py --camera 0 \\
        --intrinsics experiments/mahjong/results/camera_calib/side_cam/intrinsics.json \\
        --margins-mm 45 40 28 28
    uv run scripts/real/locate_front_cam.py --image frame.png \\
        --intrinsics experiments/mahjong/results/camera_calib/side_cam/intrinsics.json \\
        --margins-mm 45 40 28 28
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")

import cv2
import numpy as np
from calibrate_camera import CRITERIA, HEIGHT, INNER, WIDTH, open_camera
from compare_camera import put_lines, sim_camera_matrix
from pxr import Usd, UsdGeom

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "assets/scenes/mahjong"
CAMERA = "front_cam"
PAPER_MM = (297.0, 210.0)
SQUARES = (INNER[0] + 1, INNER[1] + 1)
WINDOW = "locate_front_cam"
# USD cameras look down -z with +y up; OpenCV's look down +z with +y down.
USD_TO_CV = np.diag([1.0, -1.0, -1.0])


def board_points(margins_mm, thickness_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """The inner corners in the box frame (m), row by row from the image's
    top left as findChessboardCorners orders them, and the square (mm)
    across and down the image."""
    left, right, top, bottom = margins_mm
    square = np.array(
        [
            (PAPER_MM[0] - left - right) / SQUARES[0],
            (PAPER_MM[1] - top - bottom) / SQUARES[1],
        ]
    )
    layout = json.loads((SCENE / "layout.json").read_text())
    pad = layout["pad"]
    (cx, cy), (size_x, size_y) = pad["center_xy_m"], pad["size_xy_m"]
    # The camera faces -x from beyond the pad: the image's top is the pad's
    # edge toward the arm (low x), and its left is -y.
    far_x, left_y = cx - size_x / 2, cy - size_y / 2
    z = pad["top_z_m"] + thickness_mm / 1000
    points = [
        (
            far_x + (top + (row + 1) * square[1]) / 1000,
            left_y + (left + (col + 1) * square[0]) / 1000,
            z,
        )
        for row in range(INNER[1])
        for col in range(INNER[0])
    ]
    return np.array(points), square


def pad_outline() -> np.ndarray:
    layout = json.loads((SCENE / "layout.json").read_text())
    pad = layout["pad"]
    (cx, cy), (size_x, size_y) = pad["center_xy_m"], pad["size_xy_m"]
    hx, hy = size_x / 2, size_y / 2
    corners = [(-hx, -hy), (-hx, hy), (hx, hy), (hx, -hy)]
    return np.array([(cx + x, cy + y, pad["top_z_m"]) for x, y in corners])


def sim_pose(usd: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    """R, t of the camera prim named name: x_cv = R @ x_world + t."""
    stage = Usd.Stage.Open(str(usd))
    prims = [p for p in stage.Traverse() if p.GetName() == name]
    world = np.array(
        UsdGeom.Xformable(prims[0]).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    )
    # USD matrices act on row vectors: x_world = x_local @ world.
    inverse = np.linalg.inv(world)
    return USD_TO_CV @ inverse[:3, :3].T, USD_TO_CV @ inverse[3, :3]


def view_angles(R: np.ndarray) -> dict[str, float]:
    """Heading (deg, about +z from +x), tilt below horizontal and roll of a
    camera with x_cv = R @ x_world + t."""
    forward, right = R.T @ [0, 0, 1], R.T @ [1, 0, 0]
    return {
        "heading": math.degrees(math.atan2(forward[1], forward[0])),
        "tilt_down": math.degrees(math.asin(-forward[2])),
        # Positive when the image's right side drops.
        "roll": math.degrees(math.asin(-right[2])),
    }


def detect(gray: np.ndarray, K_real, dist, K_sim) -> np.ndarray | None:
    """The inner corners in the simulated lens's pixels, or None."""
    found, corners = cv2.findChessboardCorners(gray, INNER, None)
    if not found:
        return None
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRITERIA)
    return cv2.undistortPoints(corners, K_real, dist, P=K_sim).reshape(-1, 2)


def locate(found: np.ndarray, points, expected, K_sim, R_sim, t_sim) -> dict:
    """The real camera's pose from the found corners, against the sim's."""
    # findChessboardCorners may number the corners from either end.
    if (
        np.linalg.norm(found[::-1] - expected, axis=1).mean()
        < np.linalg.norm(found - expected, axis=1).mean()
    ):
        found = found[::-1].copy()
    ok, rvec, tvec = cv2.solvePnP(points, found, K_sim, None)
    if not ok:
        return {}
    projected, _ = cv2.projectPoints(points, rvec, tvec, K_sim, None)
    R_real = cv2.Rodrigues(rvec)[0]
    position_real = -R_real.T @ tvec.ravel()
    position_sim = -R_sim.T @ t_sim
    move = position_sim - position_real
    angles_real, angles_sim = view_angles(R_real), view_angles(R_sim)
    return {
        "found": found,
        "reprojection_px": float(
            np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - found) ** 2, axis=1)))
        ),
        "offset_px": float(np.linalg.norm(found - expected, axis=1).mean()),
        "position_real_m": position_real,
        "position_sim_m": position_sim,
        # The move that takes the real camera to the sim's, in the sim
        # camera's right, down and forward.
        "move_mm": 1000 * move,
        "move_in_view_mm": 1000 * (R_sim @ move),
        "angles_real": angles_real,
        "angles_sim": angles_sim,
    }


def way(value: float, positive: str, negative: str, unit="mm", digits=1) -> str:
    return f"{abs(value):.{digits}f} {unit} {positive if value >= 0 else negative}"


def report(result: dict) -> list[str]:
    if not result:
        return ["board not found"]
    right, down, forward = result["move_in_view_mm"]
    real, sim = result["angles_real"], result["angles_sim"]
    pan = (sim["heading"] - real["heading"] + 180) % 360 - 180
    dx, dy, dz = result["move_mm"]
    fit = (
        f"corners off by {result['offset_px']:.1f} px; "
        f"fit {result['reprojection_px']:.2f} px"
    )
    move = (
        f"move camera {way(right, 'right', 'left')}, {way(-down, 'up', 'down')}, "
        f"{way(forward, 'forward', 'back')} (as it looks)"
    )
    turn = (
        f"tilt down {real['tilt_down']:.2f} -> {sim['tilt_down']:.2f} deg; "
        f"pan {way(pan, 'left', 'right', 'deg', 2)}; "
        f"roll {real['roll']:+.2f} -> {sim['roll']:+.2f} deg"
    )
    return [fit, move, f"box frame: dx {dx:+.1f}, dy {dy:+.1f}, dz {dz:+.1f} mm", turn]


def draw(view, result, expected, outline) -> None:
    cv2.polylines(view, [outline.astype(np.int32)], True, (0, 255, 0), 1)
    for u, v in expected:
        cv2.circle(view, (round(u), round(v)), 4, (0, 255, 0), 1)
    if result:
        for u, v in result["found"]:
            cv2.drawMarker(
                view, (round(u), round(v)), (0, 0, 255), cv2.MARKER_CROSS, 7, 1
            )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--camera", type=int, help="OpenCV camera index")
    source.add_argument("--image", type=Path, help="a saved 640 x 480 frame")
    parser.add_argument("--intrinsics", type=Path, help="calibrate_camera.py output")
    parser.add_argument(
        "--margins-mm",
        type=float,
        nargs=4,
        default=(38.5, 38.5, 25.0, 25.0),
        metavar=("LEFT", "RIGHT", "TOP", "BOTTOM"),
    )
    parser.add_argument("--thickness-mm", type=float, default=0.0)
    parser.add_argument(
        "--snapshots", type=Path, default=ROOT / "outputs/locate_front_cam"
    )
    args = parser.parse_args()

    usd = SCENE / "env.usda"
    K_sim = sim_camera_matrix(usd, CAMERA)
    R_sim, t_sim = sim_pose(usd, CAMERA)
    K_real, dist = K_sim, np.zeros(5)
    if args.intrinsics:
        calib = json.loads(args.intrinsics.read_text())
        if calib["image_size"] != [WIDTH, HEIGHT]:
            raise SystemExit(f"{args.intrinsics} is for {calib['image_size']}")
        K_real, dist = np.array(calib["camera_matrix"]), np.array(calib["dist_coeffs"])
    remap = cv2.initUndistortRectifyMap(
        K_real, dist, None, K_sim, (WIDTH, HEIGHT), cv2.CV_16SC2
    )

    points, square = board_points(args.margins_mm, args.thickness_mm)
    print(f"squares {square[0]:.2f} mm across, {square[1]:.2f} mm down the image")
    if abs(square[0] - square[1]) > 0.01 * square.mean():
        print("the two differ by over 1 %: check the margins")
    expected = cv2.projectPoints(points, cv2.Rodrigues(R_sim)[0], t_sim, K_sim, None)[
        0
    ].reshape(-1, 2)
    outline = cv2.projectPoints(
        pad_outline(), cv2.Rodrigues(R_sim)[0], t_sim, K_sim, None
    )[0].reshape(-1, 2)
    sim_angles = view_angles(R_sim)
    print(
        f"sim {CAMERA}: at {np.round(-R_sim.T @ t_sim, 4)} m, tilt down "
        f"{sim_angles['tilt_down']:.2f} deg, heading {sim_angles['heading']:.1f} deg"
    )

    def process(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = detect(gray, K_real, dist, K_sim)
        result = (
            {}
            if found is None
            else locate(found, points, expected, K_sim, R_sim, t_sim)
        )
        view = cv2.remap(frame, *remap, cv2.INTER_LINEAR)
        draw(view, result, expected, outline)
        lines = report(result)
        put_lines(
            view, [*lines, "green: sim corners and pad  red: found  s save  q quit"]
        )
        return view, lines

    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None or frame.shape[:2] != (HEIGHT, WIDTH):
            raise SystemExit(f"{args.image} is not a {WIDTH} x {HEIGHT} image")
        view, lines = process(frame)
        print("\n".join(lines))
        args.snapshots.mkdir(parents=True, exist_ok=True)
        out = args.snapshots / f"{args.image.stem}_located.png"
        cv2.imwrite(str(out), view)
        print(f"saved {out}")
        return

    cap = open_camera(args.camera)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, WIDTH * 3 // 2, HEIGHT * 3 // 2)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("camera stopped giving frames")
            view, lines = process(frame)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                args.snapshots.mkdir(parents=True, exist_ok=True)
                stem = time.strftime("%Y%m%d-%H%M%S")
                cv2.imwrite(str(args.snapshots / f"{stem}_raw.png"), frame)
                cv2.imwrite(str(args.snapshots / f"{stem}_located.png"), view)
                print(f"saved {args.snapshots / stem}_*.png")
                print("\n".join(lines))
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
