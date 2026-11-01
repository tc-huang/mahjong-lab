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
"""Overlay a live webcam on the frame the simulator rendered for it.

The reference is a frame of a LeRobot dataset recorded in the lightbox, e.g.
frame 0 of an episode of dataset/so101_sequence_isaac_rtx, rendered with RTX.
With --intrinsics from scripts/real/calibrate_camera.py, the live frame is first
remapped through the scene's lens for that camera, read from the scene's USD:
the real lens's distortion and focal length drop out, so what still differs
is where the camera stands and points. Without it the raw frame is shown.
--rotate-180 turns the live frame upside down first, for a webcam that gives
its image the other way up from the scene's camera; the intrinsics, measured
on unrotated frames, are turned with it.

The lens is v1's: front_cam's from the mahjong env.usda, unless --usd names
another, and gripper_cam's from assets/scenes/mahjong/layout.json
(cameras.gripper_cam), as Isaac Lab spawns that camera rather than reading it
from a USD.

For front_cam, set the scene up as in the reference: the lightbox, pad and
props stay put across episodes. For gripper_cam, and for the arm in
front_cam, hold the arm at the reference's joint state with
scripts/real/hold_pose.py, whose command this prints.

Usage:
    uv run scripts/real/compare_camera.py --camera 1 --key gripper_cam \\
        --intrinsics experiments/mahjong/results/camera_calib/gripper_cam/intrinsics.json \\
        --rotate-180 --dataset dataset/camera_check --episode 0 --frame 0
    uv run scripts/real/compare_camera.py --camera 0 --key front_cam \\
        --intrinsics experiments/mahjong/results/camera_calib/front_cam/intrinsics.json \\
        --dataset dataset/mahjong_v1/reach07_v0 --episode 0 --frame 0

Keys: 1 blend, 2 sim edges on the live frame, 3 flicker between the two;
[ and ] change the blend; g toggles a grid; s saves the live frame, raw and
remapped, with the view to --snapshots; q quits.
"""

import argparse
import json
import os
import time
from pathlib import Path

# On macOS, OpenCV's OpenCL path fails and logs errors on every run; nothing
# here needs it. It is read when cv2 loads.
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")

import cv2
import numpy as np
import pyarrow.parquet as pq
from calibrate_camera import HEIGHT, WIDTH, open_camera
from pxr import Usd, UsdGeom

ROOT = Path(__file__).resolve().parents[2]
SCENE_USD = ROOT / "assets/scenes/mahjong/env.usda"
LAYOUT = ROOT / "assets/scenes/mahjong/layout.json"
KEYS = ("front_cam", "gripper_cam")
WINDOW = "compare_camera"
MODES = ("blend", "edges", "flicker")
FLICKER_HZ = 2.5


def reference(root: Path, key: str, episode: int, frame: int):
    """The BGR image of camera key and the joint state at a dataset frame,
    with the state's names."""
    info = json.loads((root / "meta/info.json").read_text())
    video_key = f"observation.images.{key}"
    if video_key not in info["features"]:
        raise SystemExit(f"{root} has no {video_key}")
    prefix = f"videos/{video_key}/"
    rows = pq.read_table(
        root / "meta/episodes",
        columns=[
            "episode_index",
            "length",
            "data/chunk_index",
            "data/file_index",
            prefix + "chunk_index",
            prefix + "file_index",
            prefix + "from_timestamp",
        ],
        filters=[("episode_index", "=", episode)],
    ).to_pylist()
    if not rows:
        raise SystemExit(f"{root} has no episode {episode}")
    row = rows[0]
    if not 0 <= frame < row["length"]:
        raise SystemExit(f"episode {episode} has frames 0 to {row['length'] - 1}")

    video = root / info["video_path"].format(
        video_key=video_key,
        chunk_index=row[prefix + "chunk_index"],
        file_index=row[prefix + "file_index"],
    )
    cap = cv2.VideoCapture(str(video))
    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        round(row[prefix + "from_timestamp"] * info["fps"]) + frame,
    )
    ok, image = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"could not decode frame {frame} of episode {episode}")
    if image.shape[:2] != (HEIGHT, WIDTH):
        raise SystemExit(f"{video} is {image.shape[1]} x {image.shape[0]}")

    data = root / info["data_path"].format(
        chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
    )
    state = pq.read_table(
        data,
        columns=["observation.state"],
        filters=[("episode_index", "=", episode), ("frame_index", "=", frame)],
    ).column("observation.state")
    names = info["features"]["observation.state"]["names"]
    return image, np.asarray(state[0].as_py()), names


def sim_camera_matrix(usd: Path, name: str) -> np.ndarray:
    """The pinhole matrix, at WIDTH x HEIGHT, of the one camera prim named
    name in the stage."""
    stage = Usd.Stage.Open(str(usd))
    prims = [p for p in stage.Traverse() if p.GetName() == name]
    if len(prims) != 1 or not prims[0].IsA(UsdGeom.Camera):
        raise SystemExit(f"{usd} has {len(prims)} prims named {name}, not one camera")
    lens = UsdGeom.Camera(prims[0]).GetCamera()
    return pinhole(
        lens.focalLength,
        lens.horizontalAperture,
        lens.verticalAperture,
        lens.horizontalApertureOffset,
        lens.verticalApertureOffset,
    )


def pinhole(f, h_aperture, v_aperture, h_offset=0.0, v_offset=0.0) -> np.ndarray:
    """The pinhole matrix, at WIDTH x HEIGHT, of a lens given as USD gives it."""
    fx = f / h_aperture * WIDTH
    fy = f / v_aperture * HEIGHT
    # USD's aperture offsets are along +x right and +y up; image rows go down.
    cx = WIDTH / 2 + h_offset / h_aperture * WIDTH
    cy = HEIGHT / 2 - v_offset / v_aperture * HEIGHT
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])


def lens_matrix(key: str, usd: Path | None = None) -> np.ndarray:
    """The pinhole matrix of v1's camera key, or of the camera named key in
    usd."""
    if usd is not None or key == "front_cam":
        return sim_camera_matrix(usd or SCENE_USD, key)
    lens = json.loads(LAYOUT.read_text())["cameras"][key]
    return pinhole(
        lens["focal_length"], lens["horizontal_aperture"], lens["vertical_aperture"]
    )


def fov_deg(K: np.ndarray) -> tuple[float, float]:
    return (
        float(np.degrees(2 * np.arctan(WIDTH / (2 * K[0, 0])))),
        float(np.degrees(2 * np.arctan(HEIGHT / (2 * K[1, 1])))),
    )


def rotated_180(K: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """K and dist for frames turned 180 degrees: the principal point moves to
    the opposite side and the tangential coefficients change sign."""
    K, dist = K.copy(), dist.copy()
    K[0, 2] = WIDTH - 1 - K[0, 2]
    K[1, 2] = HEIGHT - 1 - K[1, 2]
    dist[2:4] *= -1
    return K, dist


def edges(image: np.ndarray) -> np.ndarray:
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    return cv2.Canny(gray, 40, 120) > 0


def compose(mode, sim, real, sim_edges, alpha) -> tuple[np.ndarray, str]:
    """The view for a mode, and what it shows."""
    if mode == "blend":
        return cv2.addWeighted(sim, alpha, real, 1 - alpha, 0), f"sim {alpha:.1f}"
    if mode == "edges":
        gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
        view = cv2.cvtColor((gray * 0.6).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        view[sim_edges] = (255, 0, 255)
        return view, "sim edges in magenta"
    if int(time.monotonic() * FLICKER_HZ) % 2:
        return sim.copy(), "SIM"
    return real.copy(), "REAL"


def draw_grid(view: np.ndarray) -> None:
    for i in (1, 2):
        x, y = WIDTH * i // 3, HEIGHT * i // 3
        cv2.line(view, (x, 0), (x, HEIGHT), (0, 255, 255), 1)
        cv2.line(view, (0, y), (WIDTH, y), (0, 255, 255), 1)
    cx, cy = WIDTH // 2, HEIGHT // 2
    cv2.drawMarker(view, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 24, 1)


def put_lines(view: np.ndarray, lines: list[str]) -> None:
    for i, text in enumerate(lines):
        org = (8, 20 + 20 * i)
        cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--key", choices=KEYS, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--intrinsics", type=Path, help="calibrate_camera.py output")
    parser.add_argument("--rotate-180", action="store_true")
    parser.add_argument("--usd", type=Path, help="the scene with the camera's lens")
    parser.add_argument(
        "--snapshots", type=Path, default=ROOT / "outputs/compare_camera"
    )
    args = parser.parse_args()

    sim, state, names = reference(args.dataset, args.key, args.episode, args.frame)
    K_sim = lens_matrix(args.key, args.usd)
    sim_fov = fov_deg(K_sim)
    print(f"sim {args.key}: FOV {sim_fov[0]:.1f} x {sim_fov[1]:.1f} deg")
    remap = None
    if args.intrinsics:
        calib = json.loads(args.intrinsics.read_text())
        if calib["image_size"] != [WIDTH, HEIGHT]:
            raise SystemExit(f"{args.intrinsics} is for {calib['image_size']}")
        K_real = np.array(calib["camera_matrix"])
        dist = np.array(calib["dist_coeffs"])
        if args.rotate_180:
            K_real, dist = rotated_180(K_real, dist)
        real_fov = fov_deg(K_real)
        print(f"real: FOV {real_fov[0]:.1f} x {real_fov[1]:.1f} deg (pinhole)")
        if real_fov[0] < sim_fov[0] or real_fov[1] < sim_fov[1]:
            print("the real camera sees less than the sim one; the remapped")
            print("frame's border is black where it has no pixels")
        remap = cv2.initUndistortRectifyMap(
            K_real,
            dist,
            None,
            K_sim,
            (WIDTH, HEIGHT),
            cv2.CV_16SC2,
        )

    print(f"reference joint state, episode {args.episode} frame {args.frame}:")
    for name, value in zip(names, state, strict=True):
        print(f"  {name:<18} {value:8.2f}")
    print("hold the arm there with:")
    print(
        "  uv run scripts/real/hold_pose.py "
        "--port <port> --id <robot id> "
        f"--dataset {args.dataset} --episode {args.episode} --frame {args.frame}"
    )

    sim_edges = edges(sim)
    real_status = "remapped through the sim lens" if remap else "raw (no --intrinsics)"
    mode, alpha, grid = "blend", 0.5, False
    cap = open_camera(args.camera)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, WIDTH * 3 // 2, HEIGHT * 3 // 2)
    try:
        while True:
            ok, raw = cap.read()
            if not ok:
                raise SystemExit("camera stopped giving frames")
            if args.rotate_180:
                raw = cv2.rotate(raw, cv2.ROTATE_180)
            real = cv2.remap(raw, *remap, cv2.INTER_LINEAR) if remap else raw
            view, shown = compose(mode, sim, real, sim_edges, alpha)
            if grid:
                draw_grid(view)
            put_lines(
                view,
                [
                    f"{mode}: {shown}",
                    f"sim ep {args.episode} frame {args.frame}; real {real_status}",
                    "1 blend  2 edges  3 flicker  [ ] blend  g grid  s save  q quit",
                ],
            )
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("1"), ord("2"), ord("3")):
                mode = MODES[key - ord("1")]
            elif key == ord("["):
                alpha = max(0.0, alpha - 0.1)
            elif key == ord("]"):
                alpha = min(1.0, alpha + 0.1)
            elif key == ord("g"):
                grid = not grid
            elif key == ord("s"):
                args.snapshots.mkdir(parents=True, exist_ok=True)
                stem = f"{time.strftime('%Y%m%d-%H%M%S')}_{args.key}"
                cv2.imwrite(str(args.snapshots / f"{stem}_real_raw.png"), raw)
                if remap:
                    path = args.snapshots / f"{stem}_real_remapped.png"
                    cv2.imwrite(str(path), real)
                cv2.imwrite(str(args.snapshots / f"{stem}_{mode}.png"), view)
                print(f"saved {args.snapshots / stem}_*.png")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
