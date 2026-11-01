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

"""Check that the stand policy stands a tile up at the stand spot, and
measure the room its motions there keep from the pad's tiles.

Runs in Isaac Lab's environment, which has Newton. --write measures and
writes stand.json (read by mahjong_lab.layout.read_stand); without it, the
check reads stand.json and exits with 1 if an episode cannot be planned,
the spot or the held center moved, or the room grew:

    python -m mahjong_lab.scripts.check_stand_tile --write assets/scenes/mahjong/stand.json
    python -m mahjong_lab.scripts.check_stand_tile

The policy (scripted.stand_policy) plans EPISODES episodes from rest, each
target face up on the pad, uniform in position within StandSpec's target
radius and in yaw over the half turn the stand task lays targets out in.
Each is planned segment after segment as the env would run it, the tile
taken to sit in the hand where the grasp holds it. The room is what the
lay-down, tip-up and leaving fill below the pad's tiles' tops: the arm's
colliders at every planned step, each convex collider cut at that height,
the tile lying flat and standing at the spot, all grown by
StandSpec.keep_out_margin_m. The pick is left out: the room around every
tile (sampling.rooms) keeps it.

Rerun it when the spot, the pad, the arm, the grasp or the policy's moves
change. Points are in the arm's frame unless the scene's is named.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
from shapely.geometry import MultiPoint, Polygon, box
from shapely.ops import unary_union

from mahjong_lab.layout import read_grasp, read_layout, read_stand
from mahjong_lab.tasks.stand.sampling import target_radius
from mahjong_lab.tasks.stand.spec import StandSpec

EPISODES = 64
"""Episodes planned: each takes the tile from its own pose on the pad, so
the grasps, set-downs and the moves after them may differ."""
SAMPLES_PER_SEGMENT = 60
"""Steps of each planned segment the arm's colliders are taken at, evenly
spread."""
TOLERANCE = 0.001
"""How far the measured room may reach past stand.json's [m]."""


def collider_shapes(kinematics) -> list[tuple[int, np.ndarray, float]]:
    """Each collider of the arm: its body, its points in the body's frame
    among which its lowest point lies in any direction, and its radius."""
    import newton

    model = kinematics.model
    shapes = []
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
    for i in range(model.shape_count):
        body = int(model.shape_body.numpy()[i])
        if body < 0 or not model.shape_flags.numpy()[i] & collide:
            continue
        xform = model.shape_transform.numpy()[i]
        rot, pos = Rotation.from_quat(xform[3:7]).as_matrix(), xform[:3]
        scale = model.shape_scale.numpy()[i]
        kind = newton.GeoType(model.shape_type.numpy()[i])
        local: np.ndarray
        if kind == newton.GeoType.BOX:
            local = np.array(np.meshgrid(*[[-h, h] for h in scale])).reshape(3, -1).T
            radius = 0.0
        elif kind == newton.GeoType.SPHERE:
            local, radius = np.zeros((1, 3)), float(scale[0])
        elif kind == newton.GeoType.CAPSULE:
            local = np.array([[0, 0, -scale[1]], [0, 0, scale[1]]])
            radius = float(scale[0])
        elif kind == newton.GeoType.CONVEX_MESH:
            local, radius = np.asarray(model.shape_source[i].vertices) * scale, 0.0
        else:
            continue
        shapes.append((body, local @ rot.T + pos, radius))
    return shapes


def below(kinematics, shapes, q: np.ndarray, height: float) -> list[Polygon]:
    """The outlines, in the arm's xy, of the arm's colliders below height at
    each pose of q, (n, joints): each convex collider cut at that height."""
    from mahjong_lab.scripted.kinematics import in_world

    parts = []
    for s in range(0, len(q), kinematics.batch):
        body_q = kinematics.body_poses(q[s : s + kinematics.batch].astype(np.float32))
        for body, local, radius in shapes:
            for w in in_world(body_q, body, local):
                z = w[:, 2]
                if z.min() - radius > height:
                    continue
                points = [w[z <= height + radius, :2]]
                lo, hi = np.flatnonzero(z < height), np.flatnonzero(z >= height)
                if len(lo) and len(hi):
                    a, b = w[lo][:, None], w[hi][None]
                    t = (height - a[..., 2]) / (b[..., 2] - a[..., 2])
                    points.append((a + (b - a) * t[..., None])[..., :2].reshape(-1, 2))
                hull = MultiPoint(np.concatenate(points)).convex_hull
                parts.append(hull.buffer(radius) if radius else hull)
    return parts


def footprints(policy) -> list[Polygon]:
    """The tile lying flat and standing at the spot, in the arm's xy."""
    width, length, thickness = policy.layout.tile_size
    out = policy.spot - policy.kinematics.pan
    out = out / np.linalg.norm(out)
    side = np.array([-out[1], out[0]])

    def rect(center, half_out, half_side):
        return Polygon(
            [
                center + out * a * half_out + side * b * half_side
                for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))
            ]
        )

    edge = policy.spot + out * thickness / 2
    return [
        rect(policy.spot, thickness / 2, width / 2),
        rect(edge + out * length / 2, length / 2, width / 2),
    ]


def targets(spec: StandSpec, layout, rng: np.random.Generator):
    """EPISODES targets' centers, in the arm's frame, and rotations: face up
    on the pad, within the target radius, at any yaw, as the stand task
    lays them out."""
    arm = np.array(layout.arm.pos)
    pan = np.array(layout.pan_axis_xy)
    center = np.array(layout.pad.center_xy)
    half = np.array(layout.pad.size_xy) / 2
    radius = target_radius(spec, read_grasp())
    width, length, thickness = layout.tile_size
    out: list[tuple[np.ndarray, np.ndarray]] = []
    while len(out) < EPISODES:
        xy = rng.uniform(center - half, center + half)
        yaw = rng.uniform(-math.pi, math.pi)
        c, s = math.cos(yaw), math.sin(yaw)
        corners = xy + np.array(
            [
                [
                    a * c * width / 2 - b * s * length / 2,
                    a * s * width / 2 + b * c * length / 2,
                ]
                for a in (-1, 1)
                for b in (-1, 1)
            ]
        )
        if (np.abs(corners - center) > half).any():
            continue
        if (np.linalg.norm(corners - pan, axis=1) > radius).any():
            continue
        rot = Rotation.from_euler("z", yaw).as_matrix()
        out.append((np.array([*xy, layout.pad.top_z + thickness / 2]) - arm, rot))
    return out


def stood(
    tile_pos: np.ndarray, tile_rot: np.ndarray, layout
) -> tuple[np.ndarray, np.ndarray]:
    """A leaning tile's center and rotation once it has rocked onto its
    end about its lower bottom edge, the glyph's up turned upright."""
    _, length, thickness = layout.tile_size
    up, face = tile_rot[:, 1], tile_rot[:, 2]
    edges = [
        tile_pos - up * length / 2 + side * face * thickness / 2 for side in (1, -1)
    ]
    edge = min(edges, key=lambda e: e[2])
    axis = np.cross(up, [0.0, 0.0, 1.0])
    if np.linalg.norm(axis) < 1e-9:
        return tile_pos, tile_rot
    lean = math.atan2(np.linalg.norm(axis), up[2])
    turn = Rotation.from_rotvec(axis / np.linalg.norm(axis) * lean)
    return edge + turn.apply(tile_pos - edge), turn.as_matrix() @ tile_rot


def simulate(policy, rng: np.random.Generator, start) -> tuple[list, str | None]:
    """Plan an episode as the env would run it, the tile following the
    gripper from the end of each grasp's close until it is let go, then
    lying flat on the board where it was let go, or, let go by the stand's
    release, rocked onto its end (stood): every segment planned, and why
    the episode stopped short, None if it did not."""
    from mahjong_lab.scripted.stand_policy import State

    k = policy.kinematics
    floor = policy.floor
    thickness = policy.layout.tile_size[2]
    tile_pos, tile_rot = start.tile_pos.copy(), start.tile_rot.copy()
    held = None

    def gripper(q):
        origin, rotation = k.gripper_pose(q[None].astype(np.float32))
        return origin[0], rotation[0].as_matrix()

    # As the env starts an episode, so a tile taken by its other end is.
    policy.start(0, rng, start)
    episode = policy.episodes[0]
    planned = []
    moves = policy.moves[0]
    while moves is not None:
        for name, end in moves.phases:
            q = moves.q[end - 1]
            if name == "close":
                origin, rot = gripper(q)
                held = (rot.T @ (tile_pos - origin), rot.T @ tile_rot)
            elif name in ("let go", "release") and held is not None:
                origin, rot = gripper(q)
                tile_pos, tile_rot = origin + rot @ held[0], rot @ held[1]
                held = None
                if name == "release":
                    tile_pos, tile_rot = stood(tile_pos, tile_rot, policy.layout)
                if name == "let go":
                    yaw = math.atan2(tile_rot[1, 0], tile_rot[0, 0])
                    tile_rot = Rotation.from_euler("z", yaw).as_matrix()
                    tile_pos = np.array([*tile_pos[:2], floor + thickness / 2])
        if held is not None:
            origin, rot = gripper(moves.q[-1])
            tile_pos, tile_rot = origin + rot @ held[0], rot @ held[1]
        policy.goal[0] = moves.q[-1]
        planned.append(moves)
        try:
            moves = episode.send(
                policy.oriented(
                    0, State(q=moves.q[-1], tile_pos=tile_pos, tile_rot=tile_rot)
                )
            )
        except StopIteration:
            moves = None
    return planned, policy.failures[0]


def measure(spec: StandSpec):
    """The room in the scene's frame, the held center, how many episodes
    could not be planned, with why, and how many segments each took."""
    from mahjong_lab.scripted.policy import REST
    from mahjong_lab.scripted.stand_policy import StandPolicy, State

    layout = read_layout()
    policy = StandPolicy(layout, spec.spot_from_pan_m, 1, coulomb=True)
    k = policy.kinematics
    shapes = collider_shapes(k)
    arm = np.array(layout.arm.pos)
    height = layout.pad.top_z + layout.tile_size[2] - arm[2]
    rng = np.random.default_rng(0)
    parts = list(footprints(policy))
    failures = []
    segments = []

    def taken(moves) -> np.ndarray:
        index = np.linspace(0, len(moves.q) - 1, min(len(moves.q), SAMPLES_PER_SEGMENT))
        return moves.q[np.round(index).astype(int)]

    for e, (center, rot) in enumerate(targets(spec, layout, rng)):
        start = State(q=REST.copy(), tile_pos=center, tile_rot=rot)
        planned, why = simulate(policy, rng, start)
        r = float(np.hypot(*(center[:2] - k.pan)))
        if why is not None:
            failures.append(f"episode {e} at {r:.3f} m: {why}")
            continue
        segments.append(len(planned))
        # The first segment's pick is the room around every tile's.
        for moves in planned[1:]:
            parts += below(k, shapes, taken(moves), height)
        print(
            f"episode {e + 1} of {EPISODES} at {r:.3f} m: {len(planned)} segments",
            flush=True,
        )
    room = unary_union(parts).buffer(spec.keep_out_margin_m)
    if room.geom_type != "Polygon":
        room = room.convex_hull
    scene = Polygon(np.array(room.exterior.coords) + arm[:2])
    return scene, policy.held, failures, segments


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the stand spot's room.")
    parser.add_argument("--write", type=Path, help="measure the room and write it here")
    args = parser.parse_args()
    wp.init()
    layout = read_layout()
    spec = StandSpec(num_tiles=1)
    pan = np.array(layout.pan_axis_xy)
    spot = pan + np.array(spec.spot_from_pan_m)
    room, held, failures, segments = measure(spec)
    print(
        "segments per episode:",
        dict(zip(*np.unique(segments, return_counts=True), strict=True)),
    )
    for failure in failures:
        print(f"failed: {failure}")
    pad = box(
        *(np.array(layout.pad.center_xy) - np.array(layout.pad.size_xy) / 2),
        *(np.array(layout.pad.center_xy) + np.array(layout.pad.size_xy) / 2),
    )
    print(
        f"room {room.area * 1e4:.1f} cm2, {room.intersection(pad).area * 1e4:.2f} cm2 "
        f"of it on the pad; {EPISODES - len(failures)} of {EPISODES} episodes planned"
    )
    if args.write:
        result = {
            "spot_from_pan_m": list(spec.spot_from_pan_m),
            "spot_xy_m": spot.tolist(),
            "keep_out_m": [list(p) for p in room.exterior.coords],
            "held_center_in_gripper_m": held.tolist(),
            "keep_out_margin_m": spec.keep_out_margin_m,
            "episodes": EPISODES,
            "unplanned": len(failures),
        }
        args.write.write_text(json.dumps(result, indent=2) + "\n")
        print(f"wrote {args.write}")
        sys.exit(0 if not failures else 1)
    known = read_stand()
    moved = not np.allclose(known.spot_xy, spot, atol=1e-6) or not np.allclose(
        known.held_center_in_gripper, held, atol=1e-6
    )
    grew = not Polygon(known.keep_out).buffer(TOLERANCE).contains(room)
    if moved:
        print("the spot or the held center moved from stand.json's")
    if grew:
        print("the room grew past stand.json's")
    sys.exit(0 if not failures and not moved and not grew else 1)


if __name__ == "__main__":
    main()
