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

"""Check how far from the shoulder_pan axis the fixed jaw's tip can touch a
tile's face on the pad.

Runs in Isaac Lab's environment, which has Newton. --write measures the
radius within which every grid point is reached and writes it, with what it
was measured with, to reach.json (read by mahjong_lab.layout.read_reach);
without it, the check reads reach.json and exits with 1 if a point within
its radius is not reached:

    python -m mahjong_lab.scripts.check_reach --write assets/scenes/mahjong/reach.json
    python -m mahjong_lab.scripts.check_reach

The tip is the layout's, the lowest vertex of the jaw's printed part. For
each point of a 1 mm grid over the pad, at the height of a face-up tile's
face, Newton's IK (scripted.kinematics) puts the tip there with the
gripper closed at its lower limit: first from random starting poses, then,
until no point is added, from the pose that reached a neighboring point. A
point is reached when a solution puts the tip within IK_TOLERANCE of it,
within the joint limits, with no collider of the gripper, the moving jaw or
the camera mount below the tip. Finding such a pose proves the point reachable; not finding one
does not prove it unreachable, so the random starts are as many as it took
for the result to stop changing.

The radius is the nearest unreached grid point's, less a grid step, the
resolution of the check. Rerun it when the pad moves or the arm changes.
Every point and pose are in the arm's frame, whose axes are the scene's.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import warp as wp

from mahjong_lab.layout import Layout, read_layout, read_reach
from mahjong_lab.scripted.kinematics import SEEDS, ArmKinematics

# A grid point per millimeter, the resolution of the task's tolerances.
STEP = 1e-3
NEIGHBORS = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]


def pad_grid(layout: Layout, stride: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Every stride-th point of the 1 mm grid over the pad, and the height of
    a face-up tile's face."""
    axes = []
    for center, size in zip(layout.pad.center_xy, layout.pad.size_xy):
        n = round(size / STEP) + 1
        axes.append((center - size / 2 + STEP * np.arange(n))[::stride])
    return axes[0], axes[1], layout.pad.top_z + layout.tile_size[2]


def reach_grid(
    reach: ArmKinematics, targets: np.ndarray, shape: tuple[int, int], seeds: int
) -> np.ndarray:
    """Which targets, a grid of shape, the tip reaches."""
    ok = np.zeros(len(targets), dtype=bool)
    poses = np.zeros((len(targets), len(reach.lower)), dtype=np.float32)

    def attempt(index: np.ndarray, starts: np.ndarray) -> None:
        for s in range(0, len(index), reach.batch):
            chunk = index[s : s + reach.batch]
            q = reach.solve(targets[chunk], starts[s : s + reach.batch])
            good = reach.check(targets[chunk], q)
            ok[chunk[good]] = True
            poses[chunk[good]] = q[good]

    rng = np.random.default_rng(0)
    for _ in range(seeds):
        index = np.flatnonzero(~ok)
        attempt(index, reach.random_starts(rng, len(index)))
    while True:
        i, j = np.unravel_index(np.flatnonzero(~ok), shape)
        source = np.full(len(i), -1)
        for di, dj in NEIGHBORS:
            ni, nj = i + di, j + dj
            inside = (ni >= 0) & (ni < shape[0]) & (nj >= 0) & (nj < shape[1])
            neighbor = np.ravel_multi_index(
                (ni.clip(0, shape[0] - 1), nj.clip(0, shape[1] - 1)), shape
            )
            take = (source < 0) & inside & ok[neighbor]
            source[take] = neighbor[take]
        frontier = source >= 0
        before = ok.sum()
        attempt(
            np.ravel_multi_index((i[frontier], j[frontier]), shape),
            poses[source[frontier]],
        )
        if ok.sum() == before:
            return ok


def unreached(seeds: int = SEEDS, stride: int = 1) -> np.ndarray:
    """The pad points, (n, 2) in the scene's frame, the tip does not reach."""
    layout = read_layout()
    assert layout.arm.rot == (0.0, 0.0, 0.0, 1.0), "the arm must not be turned"
    reach = ArmKinematics(layout, batch=8192)
    assert reach.tip_is_lowest(), "a collider of Newton's gripper sits below the tip"
    x, y, face_z = pad_grid(layout, stride)
    xy = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
    targets = np.column_stack([xy, np.full(len(xy), face_z)]) - np.array(layout.arm.pos)
    return xy[~reach_grid(reach, targets, (len(x), len(y)), seeds)]


def pan_distance(layout: Layout, xy: np.ndarray) -> np.ndarray:
    return np.hypot(*(np.asarray(xy) - np.array(layout.pan_axis_xy)).T)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check how far the tip reaches.")
    parser.add_argument(
        "--write", type=Path, help="measure the radius and write it here"
    )
    parser.add_argument(
        "--seeds", type=int, default=SEEDS, help="random starting poses per point"
    )
    parser.add_argument(
        "--stride", type=int, default=1, help="check every stride-th grid point"
    )
    args = parser.parse_args()
    wp.init()
    layout = read_layout()
    missed = pan_distance(layout, unreached(args.seeds, stride=args.stride))
    if args.write:
        x, y, _ = pad_grid(layout, args.stride)
        corners = np.array([(cx, cy) for cx in (x[0], x[-1]) for cy in (y[0], y[-1])])
        radius = (
            missed.min() - STEP * args.stride
            if len(missed)
            else pan_distance(layout, corners).max()
        )
        reach = {
            "radius_from_pan_axis_m": float(radius),
            "tip_in_gripper_m": list(layout.fixed_jaw_tip_in_gripper),
            "grid_step_m": STEP * args.stride,
            "seeds": args.seeds,
            "unreached_points": len(missed),
        }
        args.write.write_text(json.dumps(reach, indent=2) + "\n")
        print(
            f"the tip reaches every pad point within {radius:.4f} m; wrote {args.write}"
        )
        return
    radius = read_reach().radius_from_pan_axis
    inside = missed[missed <= radius]
    if len(inside):
        print(
            f"{len(inside)} pad points within {radius:.4f} m not reached, nearest at {inside.min():.4f} m"
        )
        sys.exit(1)
    print(f"the tip reaches every pad point within {radius:.4f} m")


if __name__ == "__main__":
    main()
