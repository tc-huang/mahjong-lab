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

"""Check that the arm stays clear of the real front_cam's stand, which the
scene leaves out.

Runs in Isaac Lab's environment, which has Newton, and exits with 1 if a
planned pose comes within --min-clearance of the stand:

    python -m mahjong_lab.scripts.check_camera_stand

The stand stands beyond the pad's far edge, so the targets nearest it are
the tiles the sampler can lay farthest out: for each lateral offset across
the pad, every --lateral-step, and each yaw, every --yaw-step-deg over half
a turn (a tile turned half a turn has the same corners), the largest x, to
0.5 mm, at which the tile's corners lie on the pad and within reach.json's
radius. ReachPolicy plans each from the rest pose at both ends of its
waypoint and hover heights, once per --seeds: the random starts of its IK
pick the arm's configuration, and the clearance to the post ranges from
16.5 to 37.8 mm over 16 of them at the middle of the far edge. Newton's FK
puts every collider of the arm at
every planned pose, and each stand part in layout.json, the boxes and the
camera's body, is measured by signed distance: negative inside.

Only planned poses: the servos' sag and tracking error come on top, which
is what MIN_CLEARANCE allows for. Rerun it when the camera, the pad, the
arm or the planner changes.
"""

import argparse
import itertools
import math
import sys
from dataclasses import dataclass

import newton
import numpy as np
import warp as wp

from mahjong_lab.assets import SO101_JOINTS, SO101_REST_DEG
from mahjong_lab.layout import Layout, OrientedBox, read_layout, read_reach
from mahjong_lab.scripted import reach_policy
from mahjong_lab.scripted.kinematics import ArmKinematics, collider_points, in_world
from mahjong_lab.tasks.common.sampling import corners

# What the planned poses leave out: the servos' sag and tracking error, a
# few millimeters at the tip, and the real stand's own shape.
MIN_CLEARANCE = 0.01
X_STEP = 5e-4
UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class Target:
    x: float
    y: float
    yaw: float
    """rad."""


@dataclass(frozen=True)
class Nearest:
    """A stand part's nearest approach over the checked plans."""

    clearance: float
    """m; negative when a collider is inside the part."""
    body: str
    point: tuple[float, float, float]
    target: Target
    waypoint_height: float
    hover_height: float
    seed: int
    """Of the IK's random starts."""


def far_targets(
    layout: Layout, radius: float, lateral_step: float, yaw_step: float
) -> list[Target]:
    """The tiles the sampler can lay farthest out, toward +x, on the pad's
    center line and every lateral_step to either side of it."""
    center, half = np.array(layout.pad.center_xy), np.array(layout.pad.size_xy) / 2
    sides = int(half[1] // lateral_step)
    targets = []
    for y in (center[1] + lateral_step * np.arange(-sides, sides + 1)).tolist():
        for yaw in np.arange(0.0, math.pi - 1e-9, yaw_step).tolist():
            fits = [
                x
                for x in np.arange(center[0], center[0] + half[0], X_STEP)
                if lays(layout, radius, np.array([x, y]), yaw)
            ]
            if fits:
                targets.append(Target(float(max(fits)), y, yaw))
    return targets


def lays(layout: Layout, radius: float, xy: np.ndarray, yaw: float) -> bool:
    """Whether the sampler can lay a tile at xy, yaw: its corners on the pad
    and within radius of the pan axis."""
    points = corners(layout, xy, yaw)
    center, half = np.array(layout.pad.center_xy), np.array(layout.pad.size_xy) / 2
    on_pad = (points >= center - half).all() and (points <= center + half).all()
    pan = np.array(layout.pan_axis_xy)
    return bool(on_pad and (np.hypot(*(points - pan).T) <= radius).all())


def box_distance(points: np.ndarray, lo, hi) -> np.ndarray:
    """Signed distance of points, (..., 3), to the box: negative inside."""
    lo, hi = np.asarray(lo), np.asarray(hi)
    q = np.abs(points - (lo + hi) / 2) - (hi - lo) / 2
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


def oriented_box_distance(points: np.ndarray, box: OrientedBox) -> np.ndarray:
    local = (points - np.array(box.center)) @ np.array(box.axes).T
    half = np.array(box.half_size)
    return box_distance(local, -half, half)


def stand_clearance(layout: Layout, points: np.ndarray, radii: np.ndarray) -> dict:
    """Each stand part's signed clearance to colliders at points, (..., 3) in
    the scene's frame, of radii, (...)."""
    stand = layout.cameras.front_cam_stand
    parts = {
        name: box_distance(points, lo, hi) - radii
        for name, (lo, hi) in stand.boxes.items()
    }
    parts["camera body"] = oriented_box_distance(points, stand.camera_body) - radii
    return parts


def measure(layout: Layout, targets: list[Target], seeds: int) -> dict[str, Nearest]:
    """Each stand part's nearest approach by the arm, planned to targets
    from the rest pose at both ends of the waypoint and hover heights, with
    each of seeds random starts for the IK."""
    assert layout.arm.rot == (0.0, 0.0, 0.0, 1.0), "the arm must not be turned"
    policy = reach_policy.ReachPolicy(layout, num_envs=1, coulomb=True)
    kinematics = policy.kinematics
    model = kinematics.model
    colliding = set(
        model.shape_body.numpy()[
            model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES) != 0
        ]
    )
    bodies = [
        (b, model.body_label[b].split("/")[-1], *collider_points(model, b))
        for b in sorted(colliding)
        if b >= 0
    ]
    arm = np.array(layout.arm.pos)
    rest = np.radians([SO101_REST_DEG[j] for j in SO101_JOINTS])
    face_z = layout.pad.top_z + layout.tile_size[2]
    nearest: dict[str, Nearest] = {}
    for target in targets:
        face = np.array([target.x, target.y, face_z]) - arm
        for waypoint, hover, seed in itertools.product(
            reach_policy.WAYPOINT_HEIGHT_M, reach_policy.HOVER_HEIGHT_M, range(seeds)
        ):
            rng = np.random.default_rng(seed)
            plan = policy.plan(rng, rest, face, UP, waypoint, hover)
            for part, (d, body, point) in nearest_in(
                layout, plan.q, kinematics, bodies
            ).items():
                if part not in nearest or d < nearest[part].clearance:
                    nearest[part] = Nearest(
                        d, body, point, target, waypoint, hover, seed
                    )
    return nearest


def nearest_in(
    layout: Layout, q: np.ndarray, kinematics: ArmKinematics, bodies: list
) -> dict[str, tuple[float, str, tuple[float, float, float]]]:
    """Each stand part's clearance to the arm over poses q, (n, joints), and
    the body and point, in the scene's frame, where it is least; bodies are
    (index, name, collider points, radii)."""
    arm = np.array(layout.arm.pos)
    out: dict[str, tuple[float, str, tuple[float, float, float]]] = {}
    for s in range(0, len(q), kinematics.batch):
        body_q = kinematics.body_poses(q[s : s + kinematics.batch])
        for b, name, points, radii in bodies:
            world = in_world(body_q, b, points) + arm
            for part, d in stand_clearance(layout, world, radii).items():
                i = np.unravel_index(d.argmin(), d.shape)
                if part not in out or d[i] < out[part][0]:
                    x, y, z = (float(v) for v in world[i])
                    out[part] = (float(d[i]), name, (x, y, z))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check that the arm clears the front_cam stand."
    )
    parser.add_argument("--lateral-step", type=float, default=0.02, help="m")
    parser.add_argument("--yaw-step-deg", type=float, default=30.0)
    parser.add_argument("--seeds", type=int, default=16, help="IK starts per plan")
    parser.add_argument("--min-clearance", type=float, default=MIN_CLEARANCE, help="m")
    args = parser.parse_args()
    wp.init()
    layout = read_layout()
    targets = far_targets(
        layout,
        read_reach().radius_from_pan_axis,
        args.lateral_step,
        math.radians(args.yaw_step_deg),
    )
    nearest = measure(layout, targets, args.seeds)
    heights = len(reach_policy.WAYPOINT_HEIGHT_M) * len(reach_policy.HOVER_HEIGHT_M)
    print(f"{len(targets)} targets, {heights * len(targets) * args.seeds} plans")
    for part, n in sorted(nearest.items(), key=lambda kv: kv[1].clearance):
        t = n.target
        print(
            f"{part:12s} {n.clearance * 1000:6.1f} mm, by {n.body} at "
            f"({n.point[0]:.3f}, {n.point[1]:.3f}, {n.point[2]:.3f}) m; target "
            f"({t.x:.4f}, {t.y:+.3f}) m, yaw {math.degrees(t.yaw):.0f} deg, "
            f"waypoint {n.waypoint_height * 100:.0f} cm, "
            f"hover {n.hover_height * 1000:.0f} mm, seed {n.seed}"
        )
    worst = min(n.clearance for n in nearest.values())
    if worst < args.min_clearance:
        print(f"the arm comes within {worst * 1000:.1f} mm of the stand")
        sys.exit(1)
    print(f"the arm clears the stand by {worst * 1000:.1f} mm or more")


if __name__ == "__main__":
    main()
