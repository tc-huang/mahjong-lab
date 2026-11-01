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

"""Check how far from the shoulder_pan axis the arm grasps a face-up tile on
the pad, at any yaw, and backs it straight out along its fingers; and that
it can lower a grasped tile into the tray's pocket.

Runs in Isaac Lab's environment, which has Newton. --write measures the
radius within which every grid point is grasped, the room the grasps fill
around a tile and the fingers' lean each distance takes, and writes them,
with what they were measured with, to grasp.json (read by
mahjong_lab.layout.read_grasp); without it, the check reads grasp.json and
exits with 1 if its grasp point or the tile's slide no longer match
scripted.grasp's, which it checks first, as the policies work the point out
and the tasks read it from grasp.json; if a point within its radius is not
grasped; if the room grew; or if the pocket cannot be reached:

    python -m mahjong_lab.scripts.check_grasp --write assets/scenes/mahjong/grasp.json
    python -m mahjong_lab.scripts.check_grasp

A grasp holds the tile's center at scripted.grasp's point and closes the
jaws across the tile's width either way round, so a tile's yaw needs only a
half turn: every YAW_STEP of it is tried. The fingers lean outward by the
least of scripted.grasp's TILTS that works, as scripted.kinematics.tilted
turns them, the wrist camera up, else the other way round: with the tile's
width near the radial direction, the camera sits level either way, and
turning it up asked wrist_roll past its limits. A grasp works when Newton's
IK (ArmKinematics.solve_tilted) puts the point there within the joint
limits, scripted.grasp.Clear passes the pose, and the line backing out along
the fingers to PICK_HOVER, every LINE_STEP, each point solved from the one
before, holds and passes too. Each lean tries random starting poses one at a
time, then, as the policy searches, SEEDS at once.

The grid covers where a tile's center can be, half a tile's width or more
inside the pad's edges, every 5 mm, not check_reach's 1 mm. Taking the
nearest failure less a grid step gives up at most that much of the radius.

Around a grasped tile, the arm's colliders below the tile's top fill a
rectangle along the tile's own axes, which the task keeps other tiles out
of: the largest over the grasps found in each band of distance from the pan
axis, and any nearer band, grown by how far a leaning finger sweeps inward
on its way down, its depth below the top times the lean's tangent. It
also records how far the closing jaws slide the tile along its x, against
the fixed jaw, which the task adds to the rectangle.

The pocket is checked straight down: the tile's long side along the
pocket's long axis, either way round, lowered from PLACE_HOVER to where it
sits seated, the tile square in the hand; the policy plans the place from
where the tile actually sits.

Rerun it when the pad, the tray, the arm or the grasp changes. Every point
and pose are in the arm's frame, whose axes are the scene's.
"""

import argparse
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from mahjong_lab.layout import GraspReach, Layout, read_grasp, read_layout
from mahjong_lab.scripted.grasp import (
    FINGERTIPS_ABOVE_BOTTOM,
    GRIPPER_OPEN,
    PICK_HOVER,
    PLACE_HOVER,
    TILE_OFF_FIXED_JAW,
    TILTS,
    Clear,
    grasp,
)
from mahjong_lab.scripted.kinematics import (
    FLOAT_TOLERANCE,
    SEEDS,
    ArmKinematics,
    collider_points,
    in_world,
    top_down,
)
from mahjong_lab.scripted.planning import LINE_STEP
from mahjong_lab.scripts.check_reach import STEP, pad_grid, pan_distance

YAW_STEP = math.radians(15)
"""Moves the grasp point, 7 mm off wrist_roll's axis, by under 2 mm between
neighboring yaws."""
YAWS = np.arange(0, 12) * YAW_STEP
"""A tile's yaws from the radial direction: a half turn, every YAW_STEP."""


def lines(
    kinematics: ArmKinematics,
    point: np.ndarray,
    bottoms: np.ndarray,
    rotations: np.ndarray,
    q: np.ndarray,
    offsets: np.ndarray,
    clear: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Whether the straight line from each bottom, (n, 3), to bottom +
    offset, (n, 3), holds and stays clear, the gripper turned to rotations,
    (n, 4), solved from q, (n, joints), one LINE_STEP at a time from the
    point before."""
    ok = np.ones(len(bottoms), dtype=bool)
    q = q.copy()
    length = float(np.linalg.norm(offsets, axis=1).max(initial=0.0))
    steps = math.ceil(round(length / LINE_STEP, 6))
    for k in range(1, steps + 1):
        along = bottoms + offsets * (k / steps)
        for s in range(0, len(bottoms), kinematics.batch):
            chunk = slice(s, s + kinematics.batch)
            q[chunk] = kinematics.solve_pose(
                point, along[chunk], rotations[chunk], q[chunk]
            )
            ok[chunk] &= kinematics.check_pose(
                point, along[chunk], rotations[chunk], q[chunk]
            ) & clear(q[chunk])
    return ok


def center_grid(layout: Layout, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """The pad grid's points a tile's center can be at: with its corners on
    the pad, half its width or more inside every edge."""
    x, y, _ = pad_grid(layout, stride)
    inset = layout.tile_size[0] / 2
    x0, y0 = np.array(layout.pad.center_xy) - np.array(layout.pad.size_xy) / 2
    sx, sy = layout.pad.size_xy
    keep_x = (x >= x0 + inset - 1e-9) & (x <= x0 + sx - inset + 1e-9)
    keep_y = (y >= y0 + inset - 1e-9) & (y <= y0 + sy - inset + 1e-9)
    return x[keep_x], y[keep_y]


def problems(layout: Layout, stride: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every grid point at every yaw: their points, (n, 2) in the scene's
    frame, targets, (n, 3) in the arm's, and tiles' x, (n, 3)."""
    x, y = center_grid(layout, stride)
    xy = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
    arm = np.array(layout.arm.pos)
    center_z = layout.pad.top_z + layout.tile_size[2] / 2
    radial = np.arctan2(*(xy - np.array(layout.pan_axis_xy)).T[::-1])
    yaw = (radial[:, None] + YAWS[None]).reshape(-1)
    points = np.repeat(xy, len(YAWS), axis=0)
    targets = np.column_stack([points, np.full(len(points), center_z)]) - arm
    across = np.column_stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)])
    return points, targets, across


class Grasps:
    """The least lean grasping each problem, a tile's center and its x, and
    the pose it takes."""

    def __init__(self, layout: Layout, kinematics: ArmKinematics, seeds: int):
        self.kinematics = kinematics
        self.hold = grasp(layout, kinematics)
        self.clear = Clear(layout, kinematics)
        self.seeds = seeds
        self.rng = np.random.default_rng(0)

    def attempt(
        self,
        targets: np.ndarray,
        across: np.ndarray,
        tilt: float,
        flip: bool,
        starts: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """For each problem, n at most the batch: whether it is grasped, and
        the pose."""
        k = self.kinematics
        tilts = np.full(len(targets), tilt)
        q, rotations, ok = k.solve_tilted(
            self.hold.point, targets, tilts, across, starts, flip=flip
        )
        ok &= self.clear(q)
        index = np.flatnonzero(ok)
        if len(index):
            fingers = -Rotation.from_quat(rotations[index]).apply([0.0, 0.0, 1.0])
            ok[index] = lines(
                k,
                self.hold.point,
                targets[index],
                rotations[index],
                q[index],
                -PICK_HOVER * fingers,
                self.clear,
            )
        return ok, q

    def solve(
        self, targets: np.ndarray, across: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Each problem's least lean [rad], NaN where none works, and its
        pose."""
        k = self.kinematics
        n = len(targets)
        least = np.full(n, np.nan)
        poses = np.zeros((n, len(k.lower)), dtype=np.float32)
        for tilt in TILTS:
            for flip in (False, True):
                for _ in range(self.seeds):
                    left = np.flatnonzero(np.isnan(least))
                    for s in range(0, len(left), k.batch):
                        chunk = left[s : s + k.batch]
                        ok, q = self.attempt(
                            targets[chunk],
                            across[chunk],
                            tilt,
                            flip,
                            k.random_starts(self.rng, len(chunk)),
                        )
                        least[chunk[ok]] = tilt
                        poses[chunk[ok]] = q[ok]
                # The policy's own search: SEEDS random starts at once.
                left = np.flatnonzero(np.isnan(least))
                per_batch = k.batch // SEEDS
                for s in range(0, len(left), per_batch):
                    chunk = left[s : s + per_batch]
                    index = np.repeat(chunk, SEEDS)
                    ok, q = self.attempt(
                        targets[index],
                        across[index],
                        tilt,
                        flip,
                        k.random_starts(self.rng, len(index)),
                    )
                    for i in np.flatnonzero(ok):
                        if np.isnan(least[index[i]]):
                            least[index[i]] = tilt
                            poses[index[i]] = q[i]
            missing = int(np.isnan(least).sum())
            print(
                f"lean {math.degrees(tilt):4.1f} deg: {n - missing} of {n} grasped",
                flush=True,
            )
            if not missing:
                break
        return least, poses


BAND = 0.02
"""The width of the bands of distance from the pan axis the room is kept
by: farther out, the fingers lean more and the grasp fills more."""


def keep_out(
    layout: Layout,
    kinematics: ArmKinematics,
    points: np.ndarray,
    targets: np.ndarray,
    across: np.ndarray,
    poses: np.ndarray,
    least: np.ndarray,
) -> list[tuple[float, float, float]]:
    """By band of distance from the pan axis, its far end and the half size,
    along the tile's x and y, of the rectangle around a grasped tile's
    center that holds every point of the arm's colliders below the tile's
    top, the jaws open, over every grasp found there; either way round, so
    symmetric; grown by the inward sweep of the leaning fingers. A band's
    rectangle holds its nearer bands', so a tile's room never shrinks
    outward."""
    arm = np.array(layout.arm.pos)
    thickness = layout.tile_size[2]
    top = layout.pad.top_z + thickness - arm[2]
    depth = thickness - FINGERTIPS_ABOVE_BOTTOM
    bodies = [
        (body, *collider_points(kinematics.model, body))
        for body in range(kinematics.model.body_count)
    ]
    found = np.flatnonzero(~np.isnan(least))
    reach = np.zeros((len(points), 2))
    for s in range(0, len(found), kinematics.batch):
        chunk = found[s : s + kinematics.batch]
        q = poses[chunk].copy()
        q[:, -1] = GRIPPER_OPEN
        body_q = kinematics.body_poses(q)
        x = across[chunk]
        y = np.cross([0.0, 0.0, 1.0], x)
        sweep = depth * np.tan(least[chunk])[:, None]
        for body, body_points, radii in bodies:
            if not len(body_points):
                continue
            world = in_world(body_q, body, body_points)
            low = world[..., 2] - radii < top
            offset = world - targets[chunk, None]
            along = np.abs(np.einsum("npi,ni->np", offset, x)) + radii + sweep
            beside = np.abs(np.einsum("npi,ni->np", offset, y)) + radii + sweep
            reach[chunk] = np.maximum(
                reach[chunk],
                np.stack(
                    [
                        np.where(low, along, 0.0).max(-1),
                        np.where(low, beside, 0.0).max(-1),
                    ],
                    axis=-1,
                ),
            )
    distance = pan_distance(layout, points)
    bands: list[tuple[float, float, float]] = []
    held = np.zeros(2)
    for far in np.arange(BAND, distance.max() + BAND, BAND):
        band = (distance < far) & (distance >= far - BAND)
        if band.any():
            held = np.maximum(held, reach[band].max(axis=0))
            bands.append((float(far), float(held[0]), float(held[1])))
    return bands


def pocket_held(seeds: int) -> bool:
    """Whether a grasped tile can be lowered into the pocket at both of its
    seated yaws."""
    layout = read_layout()
    kinematics = ArmKinematics(layout, SEEDS)
    hold = grasp(layout, kinematics)
    clear = Clear(layout, kinematics)
    arm = np.array(layout.arm.pos)
    seated = (
        np.array(layout.tray.pose.pos) - arm + [0, 0, layout.tray.seated_tile_center_z]
    )
    rng = np.random.default_rng(0)
    targets = np.tile(seated, (SEEDS, 1))
    held = True
    # The tile's y, its long side, along the tray's x, the pocket's long axis;
    # square in the hand, the gripper's x along the tile's.
    for tile_yaw in (math.pi / 2, -math.pi / 2):
        rotations = np.tile(top_down(tile_yaw)[0], (SEEDS, 1))
        ok = False
        for _ in range(seeds):
            q = kinematics.solve_pose(
                hold.point, targets, rotations, kinematics.random_starts(rng, SEEDS)
            )
            good = kinematics.check_pose(hold.point, targets, rotations, q)
            good &= clear(q)
            if (
                good.any()
                and lines(
                    kinematics,
                    hold.point,
                    targets[good],
                    rotations[good],
                    q[good],
                    np.tile([0.0, 0.0, PLACE_HOVER], (int(good.sum()), 1)),
                    clear,
                ).any()
            ):
                ok = True
                break
        held &= ok
        print(
            f"pocket, tile yaw {math.degrees(tile_yaw):+.0f} deg: "
            f"{'held' if ok else 'NOT held'}",
            flush=True,
        )
    return held


def summarize(
    layout: Layout, points: np.ndarray, least: np.ndarray, stride: int
) -> tuple[float, dict[str, float | None], int]:
    """The radius within which every yaw of every point is grasped, the most
    lean each 2 cm band of distance takes, None where some yaw fails, and
    how many points some yaw fails at."""
    distance = pan_distance(layout, points)
    missed = distance[np.isnan(least)]
    radius = (
        float(missed.min() - STEP * stride) if len(missed) else float(distance.max())
    )
    bands: dict[str, float | None] = {}
    for lo in np.arange(0.0, distance.max() + BAND, BAND):
        band = (distance >= lo) & (distance < lo + BAND)
        if band.any():
            leans = least[band]
            bands[f"{lo:.2f}"] = (
                None if np.isnan(leans).any() else float(np.degrees(leans.max()))
            )
    ungrasped = len({tuple(p) for p in points[np.isnan(least)]})
    return radius, bands, ungrasped


def stale(point: np.ndarray, known: GraspReach) -> list[str]:
    """The fields of grasp.json, as known reads it, that the policies no
    longer agree with: the grasp point, which scripted.grasp works out from
    the arm's colliders and the tasks read from grasp.json, against point;
    and the tile's slide against TILE_OFF_FIXED_JAW."""
    fields = []
    if not np.allclose(
        point, known.grasp_point_in_gripper, rtol=0.0, atol=FLOAT_TOLERANCE
    ):
        fields.append("grasp_point_in_gripper_m")
    if known.tile_slide != TILE_OFF_FIXED_JAW:
        fields.append("tile_slide_m")
    return fields


def main() -> None:
    parser = argparse.ArgumentParser(description="Check where the arm grasps.")
    parser.add_argument(
        "--write", type=Path, help="measure the radius and write it here"
    )
    parser.add_argument(
        "--seeds", type=int, default=8, help="random starting poses per point"
    )
    parser.add_argument(
        "--stride", type=int, default=5, help="check every stride-th mm of the grid"
    )
    args = parser.parse_args()
    wp.init()
    layout = read_layout()
    assert layout.arm.rot == (0.0, 0.0, 0.0, 1.0), "the arm must not be turned"
    kinematics = ArmKinematics(layout, 8192)
    if not args.write and (
        fields := stale(grasp(layout, kinematics).point, read_grasp())
    ):
        print(f"grasp.json's {', '.join(fields)} no longer match; rerun with --write")
        sys.exit(1)
    pocket = pocket_held(args.seeds)
    points, targets, across = problems(layout, args.stride)
    least, poses = Grasps(layout, kinematics, args.seeds).solve(targets, across)
    bands_room = keep_out(layout, kinematics, points, targets, across, poses, least)
    _, half_x, half_y = bands_room[-1]
    radius, bands, ungrasped = summarize(layout, points, least, args.stride)
    print(
        "most lean by distance from the pan axis [deg]: "
        + ", ".join(
            f"{k} {'-' if v is None else f'{v:.0f}'}" for k, v in bands.items()
        ),
        flush=True,
    )
    print(
        "room around a grasped tile, half size by distance [mm]: "
        + ", ".join(
            f"<{far:.2f} m {hx * 1000:.1f} x {hy * 1000:.1f}"
            for far, hx, hy in bands_room
        ),
        flush=True,
    )
    if args.write:
        result = {
            "radius_from_pan_axis_m": radius,
            "keep_out_half_size_in_tile_m": [half_x, half_y],
            "keep_out_by_distance_m": [list(b) for b in bands_room],
            "tile_slide_m": TILE_OFF_FIXED_JAW,
            "grasp_point_in_gripper_m": grasp(layout, kinematics).point.tolist(),
            "pick_hover_m": PICK_HOVER,
            "tilts_deg": np.degrees(TILTS).round(6).tolist(),
            "most_tilt_by_distance_deg": bands,
            "yaw_step_deg": math.degrees(YAW_STEP),
            "grid_step_m": STEP * args.stride,
            "seeds": args.seeds,
            "ungrasped_points": ungrasped,
            "pocket_held": pocket,
        }
        args.write.write_text(json.dumps(result, indent=2) + "\n")
        print(f"grasps every pad point within {radius:.4f} m; wrote {args.write}")
        sys.exit(0 if pocket else 1)
    known = read_grasp()
    grew = (
        half_x > known.keep_out_half_size[0] + STEP
        or half_y > known.keep_out_half_size[1] + STEP
    )
    if grew:
        print("the room grew past grasp.json's")
    short = radius < known.radius_from_pan_axis - STEP * args.stride
    print(
        f"grasps every pad point within {radius:.4f} m"
        + (", short of grasp.json's" if short else "")
    )
    sys.exit(0 if pocket and not grew and not short else 1)


if __name__ == "__main__":
    main()
