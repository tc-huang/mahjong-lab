"""Scripted policy that stands two mahjong tiles up side by side, like a hand.

assets/scenes/lightbox/scene_hand.usda has a red dragon and a green dragon. Each
episode drops both face up at random positions and yaws on the reachable part
of the foam pad, clear of each other and of the row. The policy stands each up
as stand_tile.py does, glyph facing the arm, then pushes the
left one against the right one. tiles_in_hand() judges the row against the
scene's tile_hand customLayerData, whose `order` lists the tiles left to right
as seen from the arm.

The jaws hold a tile by the sides that face its neighbours, so the second tile
cannot go down against the first: it goes down PLACE_GAP apart and is pushed
over. It goes down to the first's left, as seen from the arm, because after
letting go the gripper sides off toward its fixed jaw, which is on that side.

--headless runs --episodes episodes and asserts the success rate. Without it
the policy loops in the Viser viewer.
"""

import argparse
import itertools
import math

import numpy as np
import warp as wp

from env.lightbox.newton.pick_place import (
    APPROACH_SPEED,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    READY,
    TRAVEL_SPEED,
    Episode,
    view_episodes,
)
from env.lightbox.newton.scene import (
    FRAME_DT,
    ROOT,
    Sim,
    open_scene,
    rotation,
    yaw_quat,
)
from env.lightbox.newton.stand_tile import StandTilePolicy, tile_standing

SCENE_HAND = ROOT / "assets/scenes/lightbox/scene_hand.usda"
# Gap between the tiles' sides as the second one goes down. The moving jaw sits
# in it and parts about 3 mm on release; at 10 mm it pushed the first tile.
PLACE_GAP = 0.015
# The push uses the outer face of the fixed jaw near its tip, in the gripper
# frame, with the jaws closed and the fingers pointing down. It pushes this
# high above the pad, low enough that the tile slides rather than tips.
PUSH_POINT = np.array([-0.010, 0.0, -0.100])
PUSH_HEIGHT = 0.006
PUSH_START_CLEARANCE = 0.008
PUSH_SPEED = 0.01
# Gap left between the tiles when the push stops.
PUSH_GAP = 0.0005
# Tiles are dropped at least this far apart, and outside this box around the
# row's center (half extents toward the arm and along the row).
# The gripper's open jaws reach about 4 cm to the side, so a tile dropped
# nearer the row than that is grasped into the tiles already standing.
MIN_TILE_SPACING = 0.045
ROW_CLEARANCE = (0.06, 0.07)


def row_axes(target, arm_xy):
    """Unit vectors away from the arm and to its left, at the row."""
    out = np.asarray(target, dtype=float) - np.asarray(arm_xy, dtype=float)
    out /= np.linalg.norm(out)
    return out, np.array([-out[1], out[0]])


def tiles_in_hand(poses, spec, arm_xy):
    """Whether the tiles stand in a closed, straight row at the target, in
    `order` from the arm's left, glyphs upright and facing the arm.

    poses are the tiles' Newton transforms in `order`. Returns (ok, details).
    """
    per_tile = [tile_standing(pose, spec, arm_xy)[1] for pose in poses]
    standing = all(
        d["tilt_deg"] <= spec["max_tilt_deg"]
        and abs(d["face_error_deg"]) <= spec["max_face_yaw_error_deg"]
        and abs(d["height_error_m"]) <= spec["height_tolerance_m"]
        for d in per_tile
    )
    target = np.asarray(spec["target_xy_m"], dtype=float)
    out, left = row_axes(target, arm_xy)
    width = spec["tile_size_m"][1]
    gaps, depths, turns = [], [], []
    for a, b in itertools.pairwise(poses):
        step = np.asarray(a[:2]) - np.asarray(b[:2])
        gaps.append(step @ left - width)
        depths.append(abs(step @ out))
        face_a, face_b = rotation(a[3:])[:2, 2], rotation(b[3:])[:2, 2]
        turns.append(
            math.degrees(
                math.atan2(
                    face_a[0] * face_b[1] - face_a[1] * face_b[0], face_a @ face_b
                )
            )
        )
    center = np.mean([pose[:2] for pose in poses], axis=0)
    center_error = np.linalg.norm(center - target)
    ok = (
        standing
        and all(-0.001 <= gap <= spec["max_gap_m"] for gap in gaps)
        and all(depth <= spec["max_depth_offset_m"] for depth in depths)
        and all(abs(turn) <= spec["max_relative_yaw_deg"] for turn in turns)
        and center_error <= spec["max_position_error_m"]
    )
    return ok, {
        "tiles": per_tile,
        "gaps_m": gaps,
        "depth_offsets_m": depths,
        "relative_yaws_deg": turns,
        "center_error_m": center_error,
    }


class HandPolicy(StandTilePolicy):
    """Stand two tiles up side by side at the target, left to right in order.

    Observations carry "tiles", the tiles' poses in hand_spec's `order`, in
    place of "tile". hand_spec is scene_hand.usda's tile_hand customLayerData.
    """

    def __init__(self, kinematics, hand_spec, dt=FRAME_DT):
        super().__init__(kinematics, hand_spec, dt)
        self.current = 0

    def _tile(self, obs):
        return np.asarray(obs["tiles"][self.current], dtype=float)

    def _run(self, obs):
        start = self._begin(obs)
        self.phase = "ready"
        obs = yield from self._joint_move(READY, 1.0, GRIPPER_OPEN)
        target = np.asarray(self.spec["target_xy_m"], dtype=float)
        _, left = row_axes(target, self.kin.pan_axis)
        width = self.spec["tile_size_m"][1]
        self.current = 1
        obs = yield from self._stand_up(obs, target - left * width / 2)
        # Place the second by where the first actually stands. Back to READY
        # first: heading straight for the second tile, the gripper turning back
        # to point down swept low over the pad and pushed tiles away.
        first = np.asarray(obs["tiles"][1][:2], dtype=float)
        self.phase = "ready"
        obs = yield from self._joint_move(READY, 1.0)
        self.current = 0
        obs = yield from self._stand_up(obs, first + left * (width + PLACE_GAP))
        self.phase = "ready"
        obs = yield from self._joint_move(READY, 1.0)
        obs = yield from self._close_row(obs, left)
        yield from self._finish(start)

    def _close_row(self, obs, left):
        """Push the left tile along the row until it meets the right one."""
        width = self.spec["tile_size_m"][1]
        length = self.spec["tile_size_m"][0]
        height = self.spec["standing_tile_center_z_m"] - length / 2 + PUSH_HEIGHT
        pushed, other = (np.asarray(t[:2], dtype=float) for t in obs["tiles"][:2])
        lead = np.array([*(pushed + left * (width / 2 + PUSH_START_CLEARANCE)), height])
        # End in line with the other tile, PUSH_GAP short of it: the fixed jaw's
        # face drags the pushed tile toward the arm or away as it goes, which
        # straightens the row.
        end = np.array([*(other + left * (1.5 * width + PUSH_GAP)), height])
        # The gripper's x along the row's left puts the fixed jaw's outer face,
        # on its -x side, toward the push.
        yaw = math.atan2(left[1], left[0])
        above = lead + (0, 0, 0.04)
        plan = self._plan(PUSH_POINT, above, [yaw], strict=False)
        if plan is None:
            self.phase = "no push"
            return obs
        yaw, goal = plan
        self.phase = "close row"
        obs = yield from self._move(
            PUSH_POINT, above, yaw, TRAVEL_SPEED, GRIPPER_CLOSED, goal=goal
        )
        obs = yield from self._move(PUSH_POINT, lead, yaw, APPROACH_SPEED)
        obs = yield from self._move(PUSH_POINT, end, yaw, PUSH_SPEED)
        obs = yield from self._hold(0.3)
        back = end + np.array([*left * 0.005, 0.0])
        obs = yield from self._move(PUSH_POINT, back, yaw, APPROACH_SPEED)
        return (
            yield from self._move(PUSH_POINT, back + (0, 0, 0.04), yaw, APPROACH_SPEED)
        )


class HandEpisode(Episode):
    def __init__(self, stage, sim):
        super().__init__(stage, sim)
        self.spec = stage.GetRootLayer().customLayerData["tile_hand"]
        self.paths = list(self.spec["order"])
        # Every tile laid on the pad, which may be more than the task moves.
        self.on_pad = self.paths

    def sample_tiles(self, rng):
        """A pose per tile on the pad, apart from each other and from the row."""
        target = np.asarray(self.spec["target_xy_m"], dtype=float)
        out, left = row_axes(target, self.kin.pan_axis)
        placements: list[tuple[np.ndarray, float]] = []
        while len(placements) < len(self.on_pad):
            pos, yaw = self.sample_tile(rng)
            offset = pos[:2] - target
            in_row = (
                abs(offset @ out) < ROW_CLEARANCE[0]
                and abs(offset @ left) < ROW_CLEARANCE[1]
            )
            crowded = any(
                np.linalg.norm(pos[:2] - other[:2]) < MIN_TILE_SPACING
                for other, _ in placements
            )
            if not in_row and not crowded:
                placements.append((pos, yaw))
        return placements

    def make_policy(self):
        return HandPolicy(self.kin, self.spec)

    def reset_random(self, rng):
        self.reset(self.sample_tiles(rng))

    # Takes every tile's placement where Episode.reset takes one tile's pose.
    def reset(self, placements):  # type: ignore[override]
        self.sim.reset()
        self.sim.control.joint_target_q.assign(self.sim.model.joint_q)
        for path, (pos, yaw) in zip(self.on_pad, placements):
            self.sim.place(path, pos, yaw_quat(yaw))
        self.sim.step(10)
        self.policy = self.make_policy()

    def observe(self):
        q = self.sim.state.joint_q.numpy()
        return {
            "q": q[self.q_index],
            "tiles": [self.sim.pose(path) for path in self.paths],
        }

    def result(self):
        poses = [self.sim.pose(path) for path in self.paths]
        return tiles_in_hand(poses, self.spec, self.kin.pan_axis)


def run_headless(args):
    rng = np.random.default_rng(args.seed)
    stage = open_scene(path=SCENE_HAND)
    successes, failures = 0, []
    for episode in range(args.episodes):
        # A fresh simulation per episode keeps episodes independent of each
        # other, so one seed replays the same.
        run = HandEpisode(stage, Sim(stage))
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
        faces = ", ".join(f"{d['face_error_deg']:+5.1f}" for d in details["tiles"])
        tilts = ", ".join(f"{d['tilt_deg']:4.1f}" for d in details["tiles"])
        print(
            f"episode {episode:3d} {tiles}  turns {turns}  "
            f"{steps * FRAME_DT:4.1f} s  ok={ok!s:5s} "
            f"gap {details['gaps_m'][0] * 1000:+5.1f} mm  "
            f"depth {details['depth_offsets_m'][0] * 1000:4.1f} mm  "
            f"yaw {details['relative_yaws_deg'][0]:+5.1f}  faces {faces}  "
            f"tilts {tilts}  center {details['center_error_m'] * 1000:4.1f} mm  "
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
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-success", type=float, default=0.9)
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--duration", type=float, default=900)
    args = parser.parse_args()
    wp.init()
    wp.set_device("cpu")
    if args.headless:
        run_headless(args)
        return
    stage = open_scene(path=SCENE_HAND)
    sim = Sim(stage)
    view_episodes(
        stage,
        sim,
        HandEpisode(stage, sim),
        args,
        "SO-101 hand of two | Newton CPU",
        "A4 黑色泡棉墊 2 mm，紅中與青發每回合隨機擺放，要並排立在墊子中央、字面朝向手臂",
    )


if __name__ == "__main__":
    main()
