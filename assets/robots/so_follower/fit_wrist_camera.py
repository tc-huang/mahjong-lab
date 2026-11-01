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
# requires-python = ">=3.13,<3.14"
# dependencies = ["manifold3d==3.5.4", "networkx", "numpy", "opencv-python==4.13.0.92", "scipy", "trimesh==4.11.1", "usd-core==25.11"]
# ///
"""Fit the wrist webcam's pose in the arm model to a frame of the real one.

The fixed jaw is bolted to the webcam's mount, so it stands still in the
webcam's image whatever the arm does. This projects the built arm's fixed jaw
into gripper_cam, scores its outline against the edges of a real frame, and
searches two angles of assets/robots/so_follower/build_so_follower.py:
MOUNT_TURN_DEG, about the mount's bolt, which moves the jaw across the image,
and OPTICS_TILT_DEG, about the image's x, which moves it up and down. It
prints the change to each that fits best, and writes the outline before and
after over the frame, as <frame>_fit.png.

The frame is one scripts/real/compare_camera.py saves with s, the
*_real_remapped.png: the live frame, turned with --rotate-180, remapped
through the scene's lens.

Usage:
    uv run assets/robots/so_follower/fit_wrist_camera.py \\
        outputs/compare_camera/<time>_gripper_cam_real_remapped.png
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import trimesh
from build_so_follower import (
    FOLLOWER_NUT,
    INSERT,
    INSERT_STL,
    MOUNT_TURN_DEG,
    OPTICS,
    OPTICS_TILT_DEG,
    OUT_DIR,
    WEBCAM_CAMERA,
    transform,
    x_turn,
)
from pxr import Usd, UsdGeom

WIDTH, HEIGHT = 640, 480
STEPS = np.arange(-3.0, 3.01, 0.25)
CAP_PX = 10.0
MIN_SHARPNESS = 150.0
MAX_SPREAD_DEG = 1.0


def y_turn(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return transform(
        np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]), np.zeros(3)
    )


def shift(t: np.ndarray) -> np.ndarray:
    return transform(np.eye(3), t)


class Jaw:
    def __init__(self):
        arm = Usd.Stage.Open(str(OUT_DIR / "so_follower_12v_vinmooog.usda"))
        world = lambda path: (
            np.array(
                UsdGeom.Xformable(arm.GetPrimAtPath(path)).ComputeLocalToWorldTransform(
                    0
                )
            ).T
        )
        self.camera = np.linalg.inv(world(INSERT)) @ world(OPTICS)
        tri = trimesh.load(INSERT_STL)
        self.points = np.c_[np.asarray(tri.vertices) / 1000, np.ones(len(tri.vertices))]
        self.faces = np.asarray(tri.faces)
        self.nut = FOLLOWER_NUT / 1000
        self.fx = (
            WEBCAM_CAMERA["focal_length"] / WEBCAM_CAMERA["horizontal_aperture"] * WIDTH
        )

    def mask(self, d_turn: float, d_tilt: float) -> np.ndarray:
        pose = (
            shift(self.nut)
            @ y_turn(d_turn)
            @ shift(-self.nut)
            @ self.camera
            @ x_turn(d_tilt)
        )
        p = self.points @ np.linalg.inv(pose).T
        depth = -p[:, 2]
        uv = np.c_[
            WIDTH / 2 + self.fx * p[:, 0] / depth,
            HEIGHT / 2 - self.fx * p[:, 1] / depth,
        ]
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        front = (depth[self.faces] > 0.005).all(axis=1)
        cv2.fillPoly(
            mask, [np.round(uv[f]).astype(np.int32) for f in self.faces[front]], 255
        )
        return mask


def outline(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return np.concatenate(contours).reshape(-1, 2)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("frame", type=Path)
    args = parser.parse_args()

    frame = cv2.imread(str(args.frame))
    if frame is None or frame.shape[:2] != (HEIGHT, WIDTH):
        raise SystemExit(f"{args.frame} is not a {WIDTH} x {HEIGHT} image")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 90)
    lit = cv2.erode((gray >= 8).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    edges[~lit] = 0
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)

    def score(mask):
        pts = outline(mask)
        pts = pts[lit[pts[:, 1], pts[:, 0]]]
        return float(np.minimum(distance[pts[:, 1], pts[:, 0]], CAP_PX).mean())

    jaw = Jaw()
    results = sorted(
        (score(jaw.mask(d_turn, d_tilt)), d_turn, d_tilt)
        for d_turn in STEPS
        for d_tilt in STEPS
    )
    now = score(jaw.mask(0.0, 0.0))
    best, d_turn, d_tilt = results[0]
    top = np.array([r[1:] for r in results[:5]])
    spread = float(np.ptp(top, axis=0).max())

    print(f"sharpness {sharpness:.0f} (want {MIN_SHARPNESS:.0f} or more)")
    print(f"outline to edges: {now:.2f} px now, {best:.2f} px at the best fit")
    print("best fits (change in degrees):")
    for s, t, i in results[:5]:
        print(f"  MOUNT_TURN_DEG {t:+.2f}  OPTICS_TILT_DEG {i:+.2f}  ->  {s:.2f} px")
    print(
        f"set MOUNT_TURN_DEG = {MOUNT_TURN_DEG + d_turn:g} and "
        f"OPTICS_TILT_DEG = {OPTICS_TILT_DEG + d_tilt:g}"
    )
    if sharpness < MIN_SHARPNESS:
        print("warning: the frame is blurred; its edges cannot place the jaw")
    if max(abs(d_turn), abs(d_tilt)) >= STEPS[-1]:
        print("warning: the best fit is at the edge of the search; check the frame")
    if spread > MAX_SPREAD_DEG:
        print(f"warning: the best fits spread over {spread:.2f} deg; no fit stands out")

    view = frame.copy()
    for mask, color in (
        (jaw.mask(0.0, 0.0), (0, 255, 255)),
        (jaw.mask(d_turn, d_tilt), (0, 255, 0)),
    ):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(view, contours, -1, color, 1)
    out = args.frame.with_name(f"{args.frame.stem}_fit.png")
    cv2.imwrite(str(out), view)
    print(f"wrote {out}: yellow now, green at the best fit")


if __name__ == "__main__":
    main()
