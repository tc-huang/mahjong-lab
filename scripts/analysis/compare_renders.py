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

"""Compare two engines' captures of the same scenes
(src/mahjong_lab/scripts/capture_scene.py), e.g. isaacsim_physx's RTX against
ovphysx's OVRTX.

Per camera: the mean absolute pixel difference (0 to 255), the PSNR [dB] and
each file's mean brightness. Per scene: how far the arm's joints [deg] and
the tiles [mm] came to rest apart, since the engines settle the same layout
each its own way, and a moved tile is no renderer's doing. Writes
summary.json and, for the first scenes, front_cam.png and gripper_cam.png:
a row per scene of A, B and their difference brightened 4 times.

    uv run python scripts/analysis/compare_renders.py a.npz b.npz --out outputs/scenes/cmp
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

CAMERAS = ("front_cam", "gripper_cam")


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """The PSNR of uint8 images a and b [dB], inf where they are equal."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255**2 / mse))


def compare(a: dict, b: dict) -> dict:
    """How captures a and b, capture_scene.py's arrays, differ."""
    for key in ("task", "faces", "num_tiles", "seed", "hold_steps"):
        if str(a[key]) != str(b[key]):
            raise ValueError(f"the files capture different scenes: {key}")
    out: dict = {"scenes": len(a["joint_pos"])}
    for cam in CAMERAS:
        fa, fb = a[cam].astype(np.int16), b[cam].astype(np.int16)
        if fa.shape != fb.shape:
            raise ValueError(f"{cam}: {fa.shape} against {fb.shape}")
        per_scene = np.abs(fa - fb).mean(axis=(1, 2, 3))
        out[cam] = {
            "mean_abs": float(per_scene.mean()),
            "worst_scene_mean_abs": float(per_scene.max()),
            "psnr_db": psnr(a[cam], b[cam]),
            "brightness": [float(a[cam].mean()), float(b[cam].mean())],
        }
    joints = np.degrees(np.abs(a["joint_pos"] - b["joint_pos"]))
    tiles = np.linalg.norm(a["tile_pos"] - b["tile_pos"], axis=-1) * 1000
    out["joint_deg"] = {"median": float(np.median(joints)), "max": float(joints.max())}
    out["tile_mm"] = {"median": float(np.median(tiles)), "max": float(tiles.max())}
    return out


def strip(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A, B and their difference brightened 4 times, side by side."""
    diff = np.clip(np.abs(a.astype(np.int16) - b.astype(np.int16)) * 4, 0, 255)
    return np.concatenate([a, b, diff.astype(np.uint8)], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=4, help="scenes in each image")
    args = parser.parse_args()
    a, b = np.load(args.a), np.load(args.b)
    summary = {"a": str(a["physics"]), "b": str(b["physics"]), **compare(a, b)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for cam in CAMERAS:
        rows = [strip(a[cam][i], b[cam][i]) for i in range(min(args.rows, len(a[cam])))]
        Image.fromarray(np.concatenate(rows, axis=0)).save(args.out / f"{cam}.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
