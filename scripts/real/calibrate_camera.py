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
# dependencies = ["numpy==2.5.3", "opencv-python==4.13.0.92"]
# ///
"""Calibrate a webcam's intrinsics at 640 x 480 with a printed chessboard of
11 x 8 squares, that is 10 x 7 inner corners.

Follows OpenCV's Python calibration tutorial
(doc/py_tutorials/py_calib3d/py_calibration in opencv/opencv, 4.x branch),
with k3 fixed at 0: two radial coefficients suffice for a lens this narrow.

With --camera, the camera is shown first: Space saves the frame to DIR once
the board is found, q stops. Then every PNG in DIR is calibrated from, and
DIR/intrinsics.json written. Without --camera, only the calibration runs, for
example after deleting a bad view.

Usage:
    uv run scripts/real/calibrate_camera.py outputs/camera_calib/side_cam \\
        --camera 0 --square-mm 20.0
    uv run scripts/real/calibrate_camera.py outputs/camera_calib/side_cam \\
        --square-mm 20.0
"""

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")

import cv2
import numpy as np

WIDTH, HEIGHT = 640, 480
INNER = (10, 7)
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"camera {index} gave no frame")
    if frame.shape[:2] != (HEIGHT, WIDTH):
        raise SystemExit(
            f"camera {index} gives {frame.shape[1]} x {frame.shape[0]}, "
            f"not {WIDTH} x {HEIGHT}"
        )
    return cap


def capture(index: int, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    count = len(list(out.glob("*.png")))
    cap = open_camera(index)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("camera stopped giving frames")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(
                gray, INNER, None, cv2.CALIB_CB_FAST_CHECK
            )
            view = frame.copy()
            if found:
                cv2.drawChessboardCorners(view, INNER, corners, found)
            cv2.putText(
                view,
                f"{count} saved  Space: save  q: calibrate",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )
            cv2.imshow("calibrate_camera", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and found:
                cv2.imwrite(str(out / f"{count:03d}.png"), frame)
                count += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


def calibrate(directory: Path, square_mm: float) -> None:
    objp = np.zeros((INNER[0] * INNER[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : INNER[0], 0 : INNER[1]].T.reshape(-1, 2)
    objp *= square_mm / 1000

    names, objpoints, imgpoints = [], [], []
    for path in sorted(directory.glob("*.png")):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray.shape != (HEIGHT, WIDTH):
            raise SystemExit(f"{path} is {gray.shape[1]} x {gray.shape[0]}")
        found, corners = cv2.findChessboardCorners(gray, INNER, None)
        if not found:
            print(f"skipped {path.name}: board not found")
            continue
        names.append(path.name)
        objpoints.append(objp)
        imgpoints.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRITERIA))
    if not objpoints:
        raise SystemExit(f"no view in {directory} shows the board")

    rms, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, (WIDTH, HEIGHT), None, None, flags=cv2.CALIB_FIX_K3
    )
    for name, obj, img, rvec, tvec in zip(
        names, objpoints, imgpoints, rvecs, tvecs, strict=True
    ):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, mtx, dist)
        error = math.sqrt(cv2.norm(img, projected, cv2.NORM_L2SQR) / len(projected))
        print(f"{name}: {error:.3f} px")

    fx, fy = mtx[0, 0], mtx[1, 1]
    result = {
        "image_size": [WIDTH, HEIGHT],
        "camera_matrix": mtx.tolist(),
        "dist_coeffs": dist.ravel().tolist(),
        "rms_px": rms,
        "hfov_deg": math.degrees(2 * math.atan(WIDTH / (2 * fx))),
        "vfov_deg": math.degrees(2 * math.atan(HEIGHT / (2 * fy))),
    }
    path = directory / "intrinsics.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{len(names)} views, RMS reprojection error {rms:.3f} px")
    print(f"fx {fx:.1f}  fy {fy:.1f}  cx {mtx[0, 2]:.1f}  cy {mtx[1, 2]:.1f} px")
    print(f"FOV {result['hfov_deg']:.1f} x {result['vfov_deg']:.1f} deg")
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("directory", type=Path, help="where the views are saved")
    parser.add_argument("--camera", type=int, help="OpenCV index; capture first")
    parser.add_argument("--square-mm", type=float, required=True)
    args = parser.parse_args()

    if args.camera is not None:
        capture(args.camera, args.directory)
    calibrate(args.directory, args.square_mm)


if __name__ == "__main__":
    main()
