"""Scripted policy that sets two mahjong tiles up in the rack as a hand.

assets/scenes/lightbox/scene_rack.usda has a red dragon, a green dragon and the rack
from scripts/lightbox/build_rack.py just off the foam pad's near edge. Each episode
drops both tiles face up at random on the reachable part of the pad. For each
tile in the order of the scene's tile_rack customLayerData, left to right as
seen from the arm, the policy:

1. stands it up on the pad, glyph facing the arm, as
   stand_tile.py does;
2. grasps it top-down by the top of its face and back and lowers it upright
   into the rack's groove, a few millimeters right of its place;
3. slides it left, still held, until it meets the rack's end stop or the tile
   before, and lets go; it tips back onto the sloping floor.

tiles_in_rack() judges the result. --headless runs --episodes episodes and
asserts the success rate. Without it the policy loops in the Viser viewer.

--task picks the scene. "rack" is the above; "rack_one" the same with the
red dragon alone, in scene_rack_one.usda. "pick" and "sequence" lay five
tiles on the pad, 1, 2 and 3 of characters, 2 of dots and 2 of bamboo, and
set only some of them in the rack, in their customLayerData's `order`: the 2
of characters alone in scene_pick.usda, the 1, 2 and 3 of characters in
scene_sequence.usda. The policy is handed only those; a tile left on the pad
must not end up in the rack.

The jaws hold the tile by its face and back, not its sides: a jaw beside the
tile would sit between it and its neighbour. Pushing the row along with the
closed jaws' outer face does not work either: MuJoCo collides each jaw as its
convex hull, which flares out about 20 degrees going up, so the push lands on
the tiles' top edges and rolls them over the stop.
"""

import argparse
import itertools
import math

import numpy as np
import warp as wp

from env.lightbox.newton.hand import HandEpisode
from env.lightbox.newton.pick_place import (
    APPROACH_SPEED,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    READY,
    TRAVEL_SPEED,
    Episode,
    top_down,
    view_episodes,
    yaw_of,
)
from env.lightbox.newton.scene import (
    FRAME_DT,
    ROOT,
    Sim,
    open_scene,
    prim_pose,
    rotation,
)
from env.lightbox.newton.stand_tile import GRIPPER_EMPTY, StandTilePolicy

# Per --task: the scene, its task customLayerData key, the default
# --max-seconds, and the viewer's title and pad note.
TASKS = {
    "rack_one": (
        ROOT / "assets/scenes/lightbox/scene_rack_one.usda",
        "tile_rack_one",
        50.0,
        "SO-101 rack one tile | Newton CPU",
        "A4 黑色泡棉墊 2 mm，紅中每回合隨機擺放，要立進墊子前緣外的麻將架、靠左",
    ),
    "rack": (
        ROOT / "assets/scenes/lightbox/scene_rack.usda",
        "tile_rack",
        90.0,
        "SO-101 rack a hand | Newton CPU",
        "A4 黑色泡棉墊 2 mm，紅中與青發每回合隨機擺放，要依序立進墊子前緣外的麻將架、靠左排齊",
    ),
    "pick": (
        ROOT / "assets/scenes/lightbox/scene_pick.usda",
        "tile_pick",
        60.0,
        "SO-101 pick one into the rack | Newton CPU",
        "A4 黑色泡棉墊 2 mm，一萬、二萬、三萬、二筒、二索每回合隨機擺放，只把二萬立進麻將架、靠左",
    ),
    "sequence": (
        ROOT / "assets/scenes/lightbox/scene_sequence.usda",
        "tile_sequence",
        130.0,
        "SO-101 rack a sequence | Newton CPU",
        "A4 黑色泡棉墊 2 mm，一萬、二萬、三萬、二筒、二索每回合隨機擺放，要把一萬、二萬、三萬依序立進麻將架、靠左排齊",
    ),
}
# Grasping a standing tile, the fixed jaw goes down this far in front of its
# face and the moving jaw closes the tile against it from behind. Nearer, and
# the jaw catches the tile's top edge; farther, and the moving jaw tips the
# tile toward the arm first.
FIXED_JAW_GAP = 0.001
# In the gripper frame: the fixed jaw's inner face is at x = -8 mm, and the
# jaw pads are about 98 mm down the fingers.
FIXED_JAW_FACE = -0.008
PAD_DEPTH = -0.098
# How far below the tile's top the pads hold it. The fingertips reach 7 mm
# lower, which keeps them above the rack's walls.
GRIP_DEPTH = 0.007
LIFT = 0.04
PLACE_HOVER = 0.025
# The tile goes down upright, its front bottom edge this high above the floor
# at the groove's clearance from the lip, SLIDE_IN right of its place, and is
# slid left at SLIDE_SPEED until it is within SLIDE_CONTACT of the stop or the
# tile before, or SLIDE_PRESS past it.
SET_DOWN_GAP = 0.001
SLIDE_IN = 0.004
SLIDE_SPEED = 0.01
SLIDE_CONTACT = 0.0003
SLIDE_PRESS = 0.001
# A tile stood up on the pad is grasped for the rack only if its glyph's up
# is within UPRIGHT_TILT of vertical; one that has toppled since is stood up
# again, up to STAND_TRIES times in all.
UPRIGHT_TILT = math.radians(20.0)
STAND_TRIES = 2
# Let go, the tile tips back about 5 mm at its top, toward the moving jaw;
# that opens slowly, so the tile leans back with it.
RELEASE_TIME = 0.8


class Rack:
    """The rack's groove in the scene, from its tile_rack customData."""

    def __init__(self, pose, spec):
        self.pos = np.asarray(pose[:3], dtype=float)
        self.rot = rotation(pose[3:])
        self.spec = spec
        self.origin = np.asarray(spec["floor_origin_xz_m"], dtype=float)
        self.along = np.asarray(spec["floor_along_xz"], dtype=float)
        self.normal = np.asarray(spec["floor_normal_xz"], dtype=float)
        self.length, self.width, self.thickness = spec["tile_size_m"]

    def local(self, point):
        return self.rot.T @ (np.asarray(point, dtype=float) - self.pos)

    def world(self, point):
        return self.pos + self.rot @ point

    def floor_z(self, x):
        """Height of the groove floor at rack-frame x."""
        return self.origin[1] + (x - self.origin[0]) * self.along[1] / self.along[0]

    def span(self, pose):
        """The tile's (lowest, highest) y in the rack frame."""
        center, rot = self.local(pose[:3]), self.rot.T @ rotation(pose[3:])
        half = np.array([self.width, self.length, self.thickness]) / 2
        ys = [
            (center + rot @ (half * (sx, sy, sz)))[1]
            for sx in (-1, 1)
            for sy in (-1, 1)
            for sz in (-1, 1)
        ]
        return min(ys), max(ys)

    def set_down(self, tile_rot, left_y):
        """World center of a tile held with world rotation tile_rot, set down
        in the groove with its highest y at left_y (rack frame): its front
        bottom edge at the lip's clearance, SET_DOWN_GAP above the floor."""
        rot = self.rot.T @ tile_rot
        half = np.array([self.width, self.length, self.thickness]) / 2
        corners = np.array(
            [
                rot @ (half * (sx, sy, sz))
                for sx in (-1, 1)
                for sy in (-1, 1)
                for sz in (-1, 1)
            ]
        )
        front = self.origin[0] + self.spec["clearance_m"] * self.along[0]
        x = front - corners[:, 0].min()
        z = max(
            self.floor_z(x + c[0]) + SET_DOWN_GAP - c[2] for c in corners if c[2] < 0
        )
        return self.world(np.array([x, left_y - corners[:, 1].max(), z]))

    def holds(self, pose):
        """Whether the tile's center is above the groove, in whatever pose."""
        x, y, _ = self.local(pose[:3])
        back = self.origin[0] + self.spec["groove_width_m"] * self.along[0]
        low, high = self.spec["groove_y_range_m"]
        return self.origin[0] <= x <= back and low <= y <= high

    def seat(self, pose):
        """Where the tile sits in the groove: (u, v, lean_deg, face_deg).

        u and v are its center down the floor from the groove's front foot and
        up from the floor; lean is how far its glyph's up leans back from
        vertical, and face how far its face turns from square to the rack.
        """
        center, rot = self.local(pose[:3]), self.rot.T @ rotation(pose[3:])
        offset = center[[0, 2]] - self.origin
        up, face = rot[:, 1], rot[:, 2]
        return (
            offset @ self.along,
            offset @ self.normal,
            math.degrees(math.atan2(up[0], up[2])),
            math.degrees(math.atan2(face[1], -face[0])),
        )


def row_gaps(poses, rack):
    """Gaps from the stop to the first tile and between the next ones.

    By the centers, as tiles_in_hand() does: turned a little, a tile's
    corners reach past its neighbour's without the two parting.
    """
    ys = [rack.local(pose[:3])[1] for pose in poses]
    gaps = [rack.spec["stop_face_y_m"] - ys[0] - rack.width / 2]
    return gaps + [a - b - rack.width for a, b in itertools.pairwise(ys)]


def tiles_in_rack(poses, rack, spec):
    """Whether the tiles rest in the groove, glyphs facing the arm, in a closed
    row against the stop in `order` from the arm's left.

    poses are the tiles' Newton transforms in `order`; spec is the scene's
    tile_rack customLayerData. Returns (ok, details).
    """
    rack_spec = rack.spec
    per_tile = []
    for pose in poses:
        u, v, lean, face = rack.seat(pose)
        per_tile.append(
            {
                "u_m": u,
                "height_error_m": v - rack.length / 2,
                "lean_error_deg": lean - rack_spec["lean_deg"],
                "face_error_deg": face,
            }
        )
    half = rack.thickness / 2
    seated = all(
        half - 0.0005 <= d["u_m"] <= rack_spec["groove_width_m"] - half + 0.0005
        and abs(d["height_error_m"]) <= spec["height_tolerance_m"]
        and abs(d["lean_error_deg"]) <= spec["max_lean_error_deg"]
        and abs(d["face_error_deg"]) <= spec["max_face_yaw_error_deg"]
        for d in per_tile
    )
    gaps = row_gaps(poses, rack)
    ok = seated and all(-0.001 <= gap <= spec["max_gap_m"] for gap in gaps)
    return ok, {"tiles": per_tile, "gaps_m": gaps}


class RackPolicy(StandTilePolicy):
    """Stand each tile up on the pad, then set it in the rack, left to right.

    Observations carry "tiles", the tiles' poses in rack_task's `order`.
    rack_task is scene_rack.usda's tile_rack customLayerData.
    """

    def __init__(self, kinematics, rack_task, rack, dt=FRAME_DT):
        super().__init__(kinematics, rack_task, dt)
        self.rack = rack
        self.current = 0

    def _tile(self, obs):
        return np.asarray(obs["tiles"][self.current], dtype=float)

    def _run(self, obs):
        start = self._begin(obs)
        self.phase = "ready"
        obs = yield from self._joint_move(READY, 1.0, GRIPPER_OPEN)
        target = np.asarray(self.spec["target_xy_m"], dtype=float)
        left = self.rack.spec["stop_face_y_m"]
        for index in range(len(obs["tiles"])):
            self.current = index
            for _ in range(STAND_TRIES):
                obs = yield from self._stand_up(obs, target)
                self.phase = "ready"
                obs = yield from self._joint_move(READY, 1.0)
                if rotation(self._tile(obs)[3:])[2, 1] >= math.cos(UPRIGHT_TILT):
                    break
            else:
                raise RuntimeError("the tile keeps toppling once stood up")
            obs = yield from self._into_rack(obs, left)
            left = self.rack.span(self._tile(obs))[0]
            self.phase = "ready"
            obs = yield from self._joint_move(READY, 1.0)
        yield from self._finish(start)

    def _into_rack(self, obs, left_y):
        """Grasp the standing tile by the top of its face and back, set it
        down upright in the groove, slide it left until its left side meets
        left_y, and let it tip back."""
        tile = self._tile(obs)
        tile_rot = rotation(tile[3:])
        # Jaws closing along the tile's back, -z, the fixed jaw on its face:
        # the camera mount then faces the arm's left, not its base.
        yaw = math.atan2(-tile_rot[1, 2], -tile_rot[0, 2])
        grasp = np.array(
            [FIXED_JAW_FACE + FIXED_JAW_GAP + self.rack.thickness / 2, 0.0, PAD_DEPTH]
        )
        top = tile[:3] + tile_rot @ (0.0, self.rack.length / 2 - GRIP_DEPTH, 0.0)
        above = top + (0, 0, LIFT)
        yaw, goal = self._plan(grasp, above, [yaw])
        self.phase = "approach standing"
        obs = yield from self._move(
            grasp, above, yaw, TRAVEL_SPEED, GRIPPER_OPEN, goal=goal
        )
        self.phase = "descend"
        obs = yield from self._move(grasp, top, yaw, APPROACH_SPEED)
        self.phase = "grasp"
        obs = yield from self._hold(0.4, GRIPPER_CLOSED)
        obs = yield from self._hold(0.2)
        self.phase = "lift"
        obs = yield from self._move(grasp, above, yaw, APPROACH_SPEED)
        obs = yield from self._hold(0.2)
        if obs["q"][5] < GRIPPER_EMPTY:
            raise RuntimeError("the standing tile is not in the jaws")

        in_hand, in_hand_rot = self._in_hand(obs)
        # Turn the gripper so the tile's face points square to the rack,
        # toward the arm.
        face = in_hand_rot[:, 2]
        place_yaw = yaw_of(self.rack.rot) + math.pi - math.atan2(face[1], face[0])
        held_rot = top_down(place_yaw) @ in_hand_rot
        center = self.rack.set_down(held_rot, left_y - SLIDE_IN)
        above = center + (0, 0, PLACE_HOVER)
        place_yaw, goal = self._plan(in_hand, above, [place_yaw])
        self.phase = "carry to rack"
        obs = yield from self._move(in_hand, above, place_yaw, TRAVEL_SPEED, goal=goal)
        self.phase = "set down"
        obs = yield from self._move(in_hand, center, place_yaw, APPROACH_SPEED)
        self.phase = "slide left"
        obs = yield from self._slide(in_hand, center, left_y, place_yaw)
        self.phase = "release"
        obs = yield from self._hold(RELEASE_TIME, GRIPPER_OPEN)
        obs = yield from self._hold(0.3)
        self.phase = "rise"
        pos, rot = self.kin.gripper_pose(self._q)
        risen = pos + rot @ in_hand + (0, 0, PLACE_HOVER)
        return (yield from self._move(in_hand, risen, place_yaw, APPROACH_SPEED))

    def _slide(self, in_hand, start, left_y, yaw):
        """Slide the held tile left along the groove from start until its left
        side is within SLIDE_CONTACT of left_y."""
        left = self.rack.rot[:, 1]
        distance = SLIDE_IN + SLIDE_PRESS
        end = start + left * distance
        steps = max(1, round(distance / SLIDE_SPEED / self.dt))
        obs = None
        for i in range(1, steps + 1):
            target = start + (end - start) * i / steps
            q, _ = self.kin.solve(in_hand, target, top_down(yaw), self._q)
            self._step_to(q)
            obs = yield self._targets(self._gripper)
            if self.rack.span(self._tile(obs))[1] >= left_y - SLIDE_CONTACT:
                break
        return (yield from self._hold(0.2))


class RackEpisode(HandEpisode):
    """HandEpisode's tile sampling, reset and observations, in a rack scene.

    key is the scene's task customLayerData. Its `tiles`, if any, are laid on
    the pad; the policy sees and moves only those in `order`.
    """

    def __init__(self, stage, sim, key="tile_rack"):
        # HandEpisode's own __init__ reads tile_hand, which this scene lacks.
        Episode.__init__(self, stage, sim)
        self.spec = stage.GetRootLayer().customLayerData[key]
        self.paths = list(self.spec["order"])
        self.on_pad = list(self.spec.get("tiles", self.paths))
        self.tile = self.on_pad[0]
        rack = self.spec["rack"]
        self.rack = Rack(
            prim_pose(stage, rack),
            stage.GetPrimAtPath(rack).GetCustomDataByKey("tile_rack"),
        )

    def make_policy(self):
        return RackPolicy(self.kin, self.spec, self.rack)

    def result(self):
        """tiles_in_rack(), failed also by any other tile ending up in the rack."""
        poses = [self.sim.pose(path) for path in self.paths]
        ok, details = tiles_in_rack(poses, self.rack, self.spec)
        details["strays"] = [
            path
            for path in self.on_pad
            if path not in self.paths and self.rack.holds(self.sim.pose(path))
        ]
        return ok and not details["strays"], details


def run_headless(args):
    rng = np.random.default_rng(args.seed)
    scene, key = TASKS[args.task][:2]
    stage = open_scene(path=scene)
    successes, failures = 0, []
    for episode in range(args.episodes):
        # A fresh simulation per episode keeps episodes independent of each
        # other, so one seed replays the same.
        run = RackEpisode(stage, Sim(stage), key)
        placements = run.sample_tiles(rng)
        run.reset(placements)
        steps, turns = 0, 0
        was_turning = False
        try:
            while not run.policy.done and steps < args.max_seconds / FRAME_DT:
                run.step()
                turning = run.policy.phase == "quarter turn"
                turns += turning and not was_turning
                was_turning = turning
                steps += 1
        except RuntimeError as error:
            run.policy.phase = f"error: {error}"
        run.sim.step(60)
        ok, details = run.result()
        successes += ok
        if not ok:
            failures.append(episode)
        tiles = "  ".join(
            f"({pos[0]:+.3f}, {pos[1]:+.3f}) {yaw:+6.1f}" for pos, yaw in placements
        )
        seats = ", ".join(
            f"u {d['u_m'] * 1000:4.1f} h {d['height_error_m'] * 1000:+4.1f} "
            f"lean {d['lean_error_deg']:+4.1f} face {d['face_error_deg']:+4.1f}"
            for d in details["tiles"]
        )
        gaps = ", ".join(f"{g * 1000:+4.1f}" for g in details["gaps_m"])
        strays = ", ".join(path.rsplit("/", 1)[-1] for path in details["strays"])
        print(
            f"episode {episode:3d} {tiles}  turns {turns}  "
            f"{steps * FRAME_DT:4.1f} s  ok={ok!s:5s} gaps {gaps} mm  "
            f"[{seats}]{f'  strays {strays}' if strays else ''}  "
            f"phase={run.policy.phase}",
            flush=True,
        )
    rate = successes / args.episodes
    print(f"success {successes}/{args.episodes} ({rate:.0%}); failed: {failures}")
    assert rate >= args.min_success, (
        f"success rate {rate:.0%} below {args.min_success:.0%}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(TASKS), default="rack")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-success", type=float, default=0.9)
    parser.add_argument(
        "--max-seconds", type=float, default=None, help="default: per --task"
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--duration", type=float, default=900)
    args = parser.parse_args()
    scene, key, max_seconds, title, pad_note = TASKS[args.task]
    if args.max_seconds is None:
        args.max_seconds = max_seconds
    wp.init()
    wp.set_device("cpu")
    if args.headless:
        run_headless(args)
        return
    stage = open_scene(path=scene)
    sim = Sim(stage)
    view_episodes(stage, sim, RackEpisode(stage, sim, key), args, title, pad_note)


if __name__ == "__main__":
    main()
