"""Check how far from the shoulder_pan axis the arm grasps a face-up tile on
the pad top-down, at any yaw, and lifts it straight up; and that it can
lower a grasped tile into the tray's pocket the same way.

Runs in Isaac Lab's environment, which has Newton. --write measures the
radius within which every grid point is grasped and writes it, with what it
was measured with, to grasp.json (read by env.mahjong.layout.read_grasp);
without it, the check reads grasp.json and exits with 1 if a point within
its radius is not grasped, or the pocket cannot be reached:

    python -m env.mahjong.tools.check_grasp --write assets/scenes/mahjong/grasp.json
    python -m env.mahjong.tools.check_grasp

A grasp holds the tile's center at scripted.grasp's point, the fingers
straight down. The jaws close across the tile's width either way round, so
a tile at any yaw is grasped if every gripper yaw within a quarter turn of
the radial direction is: that keeps wrist_roll within about 90 degrees of
its zero, 55 or more short of its limits. For each point of a grid over
the pad and each of those yaws, every ROLL_STEP, Newton's IK
(scripted.kinematics) puts the point there and solves the line straight up
to PICK_HOVER, every LINE_STEP, each point from the one below; the attempt
holds when the pose and the whole line do, within the joint limits. A point
is tried first from random starting poses, then from the pose that grasped
a neighboring point, until no point is added, then, as the policy searches,
from SEEDS random starts at once, every distinct configuration found tried
for its line: the arm grasps most points in more than one configuration,
and in some wrist_flex sits at its limit and the line cannot rise, so a
point counts as grasped when any configuration lifts it, as the policy
picks one whose line holds.

The grid covers where a tile's center can be, half a tile's width or more
inside the pad's edges, and is 5 mm, not check_reach's 1 mm: each point
takes a line of 40 IK steps at 13 yaws, and a 5 mm run takes about 5
minutes on one CPU core, a 1 mm one about 2 hours. Taking the nearest
failure less a grid step gives up at most that much of the radius.

The pocket is checked the same way: the tile's long side along the pocket's
long axis, either way round, lowered from PLACE_HOVER to where it sits
seated, the tile square in the hand: on Newton the jaws turned it 0.08
degrees as they closed (not yet measured on PhysX), and the policy plans the
place from where the tile actually sits.

Around a grasped tile, the arm's colliders below the tile's top fill a
rectangle along the tile's own axes, which the task keeps other tiles out
of; --write records its half size, and the check that it still holds. It
also records how far the closing jaws slide the tile along its x, against
the fixed jaw, which the task adds to the rectangle.

The radius is the nearest ungrasped grid point's, less a grid step. Rerun
it when the pad, the tray or the arm changes, or the grasp. Every point and
pose are in the arm's frame, whose axes are the scene's.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from env.mahjong.layout import read_grasp, read_layout
from env.mahjong.scripted.grasp import (
    GRIPPER_OPEN,
    PICK_HOVER,
    PLACE_HOVER,
    TILE_OFF_FIXED_JAW,
    Grasp,
    grasp,
)
from env.mahjong.scripted.kinematics import (
    SEEDS,
    ArmKinematics,
    collider_points,
    in_world,
    top_down,
)
from env.mahjong.tools.check_reach import NEIGHBORS, STEP, pad_grid, pan_distance

ROLL_STEP = math.radians(15)
"""Moves the grasp point, 7 mm off wrist_roll's axis, by under 2 mm between
neighboring yaws."""
YAW_OFFSETS = np.arange(-6, 7) * ROLL_STEP
"""Gripper yaws from the radial direction: a half turn, every ROLL_STEP."""
INNER_REPORT = 0.235
"""Points closer than this to the pan axis that are not grasped are
listed, short of the boundary near 0.25 m."""
LINE_STEP = 1e-3
"""As the reach policy's descent: the task's tolerances' resolution."""


def lines(
    kinematics: ArmKinematics,
    point: np.ndarray,
    bottoms: np.ndarray,
    rotations: np.ndarray,
    q: np.ndarray,
    height: float,
) -> np.ndarray:
    """Whether the line straight up from each bottom, (n, 3), to height above
    it holds, the gripper turned to rotations, (n, 4), solved up from q,
    (n, joints), one LINE_STEP at a time from the point below."""
    ok = np.ones(len(bottoms), dtype=bool)
    q = q.copy()
    for k in range(1, math.ceil(height / LINE_STEP) + 1):
        up = np.array([0.0, 0.0, min(k * LINE_STEP, height)])
        for s in range(0, len(bottoms), kinematics.batch):
            chunk = slice(s, s + kinematics.batch)
            q[chunk] = kinematics.solve_pose(
                point, bottoms[chunk] + up, rotations[chunk], q[chunk]
            )
            ok[chunk] &= kinematics.check_pose(
                point, bottoms[chunk] + up, rotations[chunk], q[chunk]
            )
    return ok


def grasp_grid(
    kinematics: ArmKinematics,
    hold: Grasp,
    targets: np.ndarray,
    rotations: np.ndarray,
    shape: tuple[int, int],
    seeds: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Which targets, a grid of shape, are grasped and lifted PICK_HOVER with
    the gripper turned to rotations, (n, 4), and the poses that grasp them."""
    ok = np.zeros(len(targets), dtype=bool)
    poses = np.zeros((len(targets), len(kinematics.lower)), dtype=np.float32)

    def attempt(index: np.ndarray, starts: np.ndarray) -> None:
        for s in range(0, len(index), kinematics.batch):
            chunk = index[s : s + kinematics.batch]
            q = kinematics.solve_pose(
                hold.point, targets[chunk], rotations[chunk], starts[s : s + len(chunk)]
            )
            good = kinematics.check_pose(
                hold.point, targets[chunk], rotations[chunk], q
            )
            posed = chunk[good]
            lifted = lines(
                kinematics,
                hold.point,
                targets[posed],
                rotations[posed],
                q[good],
                PICK_HOVER,
            )
            ok[posed[lifted]] = True
            poses[posed[lifted]] = q[good][lifted]

    rng = np.random.default_rng(0)
    for _ in range(seeds):
        index = np.flatnonzero(~ok)
        attempt(index, kinematics.random_starts(rng, len(index)))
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
            break
    # The points left get the policy's own search: SEEDS random starts at
    # once, and every distinct configuration found tried for its line.
    per_batch = kinematics.batch // SEEDS
    left = np.flatnonzero(~ok)
    for s in range(0, len(left), per_batch):
        chunk = left[s : s + per_batch]
        index = np.repeat(chunk, SEEDS)
        q = kinematics.solve_pose(
            hold.point,
            targets[index],
            rotations[index],
            kinematics.random_starts(rng, len(index)),
        )
        good = kinematics.check_pose(hold.point, targets[index], rotations[index], q)
        found = np.unique(
            np.column_stack([index[good], np.round(q[good], 2)]),
            axis=0,
            return_index=True,
        )[1]
        tried = np.flatnonzero(good)[found]
        lifted = lines(
            kinematics,
            hold.point,
            targets[index[tried]],
            rotations[index[tried]],
            q[tried],
            PICK_HOVER,
        )
        ok[index[tried[lifted]]] = True
        poses[index[tried[lifted]]] = q[tried[lifted]]
    return ok, poses


def center_grid(layout, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """The pad grid's points a tile's center can be at: with its corners on
    the pad, half its width or more inside every edge."""
    x, y, _ = pad_grid(layout, stride)
    inset = layout.tile_size[0] / 2
    (x0, y0), (sx, sy) = (
        np.array(layout.pad.center_xy) - np.array(layout.pad.size_xy) / 2,
        layout.pad.size_xy,
    )
    keep_x = (x >= x0 + inset - 1e-9) & (x <= x0 + sx - inset + 1e-9)
    keep_y = (y >= y0 + inset - 1e-9) & (y <= y0 + sy - inset + 1e-9)
    return x[keep_x], y[keep_y]


def ungrasped(seeds: int, batch: int = 8192, stride: int = 5) -> np.ndarray:
    """The pad points, (n, 2) in the scene's frame, not grasped at every yaw
    within a quarter turn of the radial direction."""
    layout = read_layout()
    assert layout.arm.rot == (0.0, 0.0, 0.0, 1.0), "the arm must not be turned"
    kinematics = ArmKinematics(layout, batch)
    hold = grasp(layout, kinematics)
    x, y = center_grid(layout, stride)
    xy = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
    center_z = layout.pad.top_z + layout.tile_size[2] / 2
    arm = np.array(layout.arm.pos)
    targets = np.column_stack([xy, np.full(len(xy), center_z)]) - arm
    radial = np.arctan2(*(xy - np.array(layout.pan_axis_xy)).T[::-1])
    grasped = np.ones(len(xy), dtype=bool)
    for offset in YAW_OFFSETS:
        rotations = top_down(radial + offset)
        ok, _ = grasp_grid(
            kinematics, hold, targets, rotations, (len(x), len(y)), seeds
        )
        grasped &= ok
        print(
            f"yaw {math.degrees(offset):+5.0f} deg from radial: "
            f"{(~ok).sum()} of {len(ok)} points not grasped",
            flush=True,
        )
        near = ~ok & (pan_distance(layout, xy) < INNER_REPORT)
        for px, py in xy[near]:
            r = float(pan_distance(layout, np.array([px, py])))
            print(f"  not grasped at ({px:.4f}, {py:.4f}), {r:.4f} m", flush=True)
    missed = pan_distance(layout, xy[~grasped])
    bins = np.arange(0.10, 0.38, 0.02)
    counts, _ = np.histogram(missed, bins)
    every, _ = np.histogram(pan_distance(layout, xy), bins)
    print(
        "not grasped by distance from the pan axis [m]: "
        + ", ".join(f"{b:.2f} {c}/{a}" for b, c, a in zip(bins, counts, every) if a),
        flush=True,
    )
    return xy[~grasped]


def keep_out(seeds: int, radius: float) -> tuple[float, float]:
    """Half the size, along the tile's x and y, of the rectangle around a
    grasped tile's center that holds every point of the arm's colliders
    below the tile's top, the jaws open; either way round the jaws close,
    so symmetric. The descent is straight down, so nothing above the top
    at the grasp came lower on the way. Taken at the pad's nearest and
    farthest points on the center line within the radius, at every yaw
    offset."""
    layout = read_layout()
    kinematics = ArmKinematics(layout, SEEDS)
    hold = grasp(layout, kinematics)
    arm = np.array(layout.arm.pos)
    width, _, thickness = layout.tile_size
    center_z = layout.pad.top_z + thickness / 2 - arm[2]
    bodies = [
        (body, *collider_points(kinematics.model, body))
        for body in range(kinematics.model.body_count)
    ]
    pan = np.array(layout.pan_axis_xy) - arm[:2]
    near = layout.pad.center_xy[0] - layout.pad.size_xy[0] / 2 - arm[0]
    rng = np.random.default_rng(0)
    half = np.zeros(2)
    for x in (near + width, pan[0] + radius - width):
        target = np.array([x, pan[1], center_z])
        for offset in YAW_OFFSETS:
            rotation = top_down(offset)[0]
            targets = np.tile(target, (SEEDS, 1))
            rotations = np.tile(rotation, (SEEDS, 1))
            poses = np.concatenate(
                [
                    (q := kinematics.solve_pose(hold.point, targets, rotations, s))[
                        kinematics.check_pose(hold.point, targets, rotations, q)
                    ]
                    for s in (
                        kinematics.random_starts(rng, SEEDS) for _ in range(seeds)
                    )
                ]
            )
            assert len(poses), f"no grasp at {target}, yaw {offset}"
            q = poses[:1].copy()
            q[:, -1] = GRIPPER_OPEN
            body_q = kinematics.body_poses(q)
            to_tile = Rotation.from_quat(rotation).inv()
            for body, points, radii in bodies:
                if not len(points):
                    continue
                world = in_world(body_q, body, points)[0]
                low = world[:, 2] - radii < center_z + thickness / 2
                local = to_tile.apply(world[low] - target)
                if len(local):
                    reach = np.abs(local[:, :2]) + radii[low, None]
                    half = np.maximum(half, reach.max(axis=0))
    return float(half[0]), float(half[1])


def pocket_held(seeds: int) -> bool:
    """Whether a grasped tile can be lowered into the pocket at both of its
    seated yaws."""
    layout = read_layout()
    kinematics = ArmKinematics(layout, SEEDS)
    hold = grasp(layout, kinematics)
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
        poses = np.concatenate(
            [
                (q := kinematics.solve_pose(hold.point, targets, rotations, starts))[
                    kinematics.check_pose(hold.point, targets, rotations, q)
                ]
                for starts in (
                    kinematics.random_starts(rng, SEEDS) for _ in range(seeds)
                )
            ]
        )
        ok = len(poses) > 0 and bool(
            lines(
                kinematics,
                hold.point,
                np.tile(seated, (len(poses), 1)),
                np.tile(rotations[0], (len(poses), 1)),
                poses,
                PLACE_HOVER,
            ).any()
        )
        held &= ok
        print(
            f"pocket, tile yaw {math.degrees(tile_yaw):+.0f} deg: "
            f"{len(poses)} poses, {'held' if ok else 'NOT held'}",
            flush=True,
        )
    return held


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
    pocket = pocket_held(args.seeds)
    missed = pan_distance(layout, ungrasped(args.seeds, stride=args.stride))
    if args.write:
        x, y = center_grid(layout, args.stride)
        corners = np.array([(cx, cy) for cx in (x[0], x[-1]) for cy in (y[0], y[-1])])
        radius = (
            missed.min() - STEP * args.stride
            if len(missed)
            else pan_distance(layout, corners).max()
        )
        kinematics = ArmKinematics(layout, 1)
        half_x, half_y = keep_out(args.seeds, float(radius))
        result = {
            "radius_from_pan_axis_m": float(radius),
            "keep_out_half_size_in_tile_m": [half_x, half_y],
            "tile_slide_m": TILE_OFF_FIXED_JAW,
            "grasp_point_in_gripper_m": grasp(layout, kinematics).point.tolist(),
            "pick_hover_m": PICK_HOVER,
            "yaw_offsets_deg": np.degrees(YAW_OFFSETS).round(6).tolist(),
            "grid_step_m": STEP * args.stride,
            "seeds": args.seeds,
            "ungrasped_points": len(missed),
            "pocket_held": pocket,
        }
        args.write.write_text(json.dumps(result, indent=2) + "\n")
        print(f"grasps every pad point within {radius:.4f} m; wrote {args.write}")
        sys.exit(0 if pocket else 1)
    radius = read_grasp().radius_from_pan_axis
    half = keep_out(args.seeds, radius)
    if not np.allclose(half, read_grasp().keep_out_half_size, atol=STEP):
        print(f"the keep-out is {np.round(half, 4)} m, not grasp.json's")
        pocket = False
    inside = missed[missed <= radius]
    if len(inside):
        print(
            f"{len(inside)} pad points within {radius:.4f} m not grasped, "
            f"nearest at {inside.min():.4f} m"
        )
    else:
        print(f"grasps every pad point within {radius:.4f} m")
    sys.exit(0 if pocket and not len(inside) else 1)


if __name__ == "__main__":
    main()
