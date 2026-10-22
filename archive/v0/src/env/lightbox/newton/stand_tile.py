"""Scripted policy that stands the mahjong tile up in assets/scenes/lightbox/scene_stand.usda.

Each episode drops the tile face up at a random position and yaw on the
reachable part of the foam pad. The policy grasps it top-down across its
22 mm width, carries it flat to the target and lays it down there, glyph's top
pointing away from the arm. Then it tips the tile up about its near bottom
edge, which stays on the pad, to STAND_TILT short of upright, and lets go; the
tile rocks back onto its short end, glyph upright and facing the arm.
tile_standing() judges the result against the scene's tile_stand
customLayerData.

The arm cannot hold the tile upright that low: with the fingers level, the
wrist_flex limit keeps the gripper about 10 cm above the pad. Let go leaning
STAND_TILT, the tile rocks back onto its end; it would topple over only past
about 30 degrees. Turned over in the air instead of on the pad, the tile slid
out of the jaws, which hold it only near their tips.

For the glyph to end up upright, the grasp must close the jaws along the
tile's own +x, which the wrist cannot roll to when that points back at the
arm. Then the policy first picks the tile the other way round, turns it a
quarter turn and puts it back down.

--headless runs --episodes episodes and asserts the success rate. Without it
the policy loops in the Viser viewer.
"""

import argparse
import math

import numpy as np
import warp as wp

from env.lightbox.newton.pick_place import (
    APPROACH_SPEED,
    GRASP_POINT,
    GRIPPER_OPEN,
    GRIPPER_RELEASE,
    NEAR,
    READY,
    TILE,
    TRAVEL_SPEED,
    Episode,
    ScriptedPolicy,
    min_jerk,
    view_episodes,
    yaw_of,
)
from env.lightbox.newton.scene import FRAME_DT, ROOT, Sim, open_scene, rotation

SCENE_STAND = ROOT / "assets/scenes/lightbox/scene_stand.usda"
# How far the tile leans away from the arm when it is let go. The set-down
# pose solves from about 20 degrees at the target; much past that, the
# jaws opening can tip the tile over its outer edge.
STAND_TILT = math.radians(20.0)
# The grasp point sits this far from the tile's center toward the top of its
# glyph, so the gripper holds the tile's upper part and stays clear of the pad.
GRASP_ALONG = 0.007
# A grasp counts as holding the tile when its center is this close to where the
# grasp aimed; otherwise it is tried again, up to GRASP_ATTEMPTS times.
GRASP_TOLERANCE = 0.01
GRASP_ATTEMPTS = 2
# Turns tried, in order, to bring the upright-glyph grasp within the wrist's
# reach; near the pad's corners a quarter turn either way can fall short.
QUARTER_TURNS = tuple(math.radians(a) for a in (90, -90, 135, -135, 45, -45))
# A tile found out of the jaws once laid down or tipped up is picked up again,
# up to STAND_ATTEMPTS tries in all. Past GRIPPER_EMPTY the jaws have closed
# on nothing.
STAND_ATTEMPTS = 2
GRIPPER_EMPTY = -0.1
# Height of the tile's lowest edge above the pad when it is let go.
SET_DOWN_GAP = 0.001
# The tile is carried flat, top-down, as high above the pad as the arm reaches
# of CARRY_HEIGHTS, so it clears tiles already standing. It is laid down at the
# target, glyph's top pointing away from the arm, and tipped up about its near
# bottom edge, which stays on the pad, over TIP_TIME. Turned over in the air
# instead, it slid out of the jaws, which hold it only near their tips.
CARRY_HEIGHTS = (0.09, 0.07, 0.05)
# Where the arm cannot reach straight above the laid-down pose, the carry ends
# this much nearer the arm and the tile goes down and out from there.
CARRY_INSETS = (0.0, 0.02, 0.04)
TIP_TIME = 2.5
# Tipped up, a tile leaning this much more than STAND_TILT is tipped on.
TIP_TOLERANCE = math.radians(4.0)
# After letting go, the gripper sides this far off the tile, away from the
# fixed jaw's inner face, rises this far, then rises to the highest of
# CLEAR_HEIGHTS above the pad that it reaches.
FIXED_JAW_CLEARANCE = 0.005
BACK_OUT = 0.04
CLEAR_HEIGHTS = (0.12, 0.10, 0.08)


def tile_standing(tile_pose, spec, arm_xy):
    """Whether the tile stands on its end at the target, glyph upright and
    facing the arm, per the tile_stand spec. Returns (standing, details)."""
    rot = rotation(tile_pose[3:])
    # The tile's +y is the top of its glyph, its +z the glyph face's normal.
    tilt = math.degrees(math.acos(np.clip(rot[2, 1], -1.0, 1.0)))
    face, to_arm = rot[:2, 2], np.asarray(arm_xy) - tile_pose[:2]
    cross = face[0] * to_arm[1] - face[1] * to_arm[0]
    face_error = math.degrees(math.atan2(cross, face @ to_arm))
    position_error = np.linalg.norm(tile_pose[:2] - np.asarray(spec["target_xy_m"]))
    height_error = tile_pose[2] - spec["standing_tile_center_z_m"]
    standing = (
        tilt <= spec["max_tilt_deg"]
        and abs(face_error) <= spec["max_face_yaw_error_deg"]
        and position_error <= spec["max_position_error_m"]
        and abs(height_error) <= spec["height_tolerance_m"]
    )
    return standing, {
        "tilt_deg": tilt,
        "face_error_deg": face_error,
        "position_error_m": position_error,
        "height_error_m": height_error,
    }


class StandTilePolicy(ScriptedPolicy):
    """Stand the tile on its end at the target, glyph facing the arm.

    stand_spec is scene_stand.usda's tile_stand customLayerData.
    """

    def __init__(self, kinematics, stand_spec, dt=FRAME_DT):
        super().__init__(kinematics, dt)
        self.spec = stand_spec

    def _run(self, obs):
        start = self._begin(obs)
        self.phase = "ready"
        obs = yield from self._joint_move(READY, 1.0, GRIPPER_OPEN)
        target = np.asarray(self.spec["target_xy_m"], dtype=float)
        obs = yield from self._stand_up(obs, target)
        yield from self._finish(start)

    def _stand_up(self, obs, target):
        """Pick the tile, stand it up at target, and back the gripper out.

        A tile that slips out on the way is picked up again where it lies.
        """
        for _ in range(STAND_ATTEMPTS):
            obs, held = yield from self._try_stand_up(obs, target)
            if held:
                return obs
            self.phase = "dropped"
            obs = yield from self._joint_move(READY, 1.0, GRIPPER_OPEN)
        raise RuntimeError("the tile keeps slipping out of the jaws")

    def _try_stand_up(self, obs, target):
        """_stand_up, once; returns (obs, whether the tile stayed in hand)."""
        offset = np.array([0.0, GRASP_ALONG, 0.0])
        for _ in range(GRASP_ATTEMPTS):
            if not self._reachable(obs, offset):
                obs = yield from self._quarter_turn(obs)
                if not self._reachable(obs, offset):
                    raise RuntimeError("no grasp that stands the glyph upright")
            # Jaws closing along the tile's +x keep the gripper's +y, the side
            # of its camera mount, along the glyph's up.
            tile_yaw = yaw_of(rotation(self._tile(obs)[3:]))
            obs, yaw, lifted = yield from self._pick(obs, offset, [tile_yaw])
            in_hand, in_hand_rot = self._in_hand(obs)
            if np.linalg.norm(in_hand - (GRASP_POINT - offset)) < GRASP_TOLERANCE:
                break
            # Let go of whatever the jaws hold where it is, then rise clear.
            self.phase = "missed"
            obs = yield from self._hold(0.3, GRIPPER_OPEN)
            obs = yield from self._move(GRASP_POINT, lifted, yaw, APPROACH_SPEED)
            obs = yield from self._joint_move(READY, 1.0)
        else:
            raise RuntimeError("the tile is not in the jaws")
        flat, out = self._lean_pose(target, math.pi / 2)
        # Jaws across the row, so that the tile tips up about the gripper's x.
        lay_yaw = math.atan2(out[1], out[0]) - math.pi / 2 - yaw_of(in_hand_rot)
        pad_top = (
            self.spec["standing_tile_center_z_m"] - self.spec["tile_size_m"][0] / 2
        )
        carry = None
        for inset in CARRY_INSETS:
            for height in CARRY_HEIGHTS:
                over = np.array([*(flat[:2] - out[:2] * inset), pad_top + height])
                carry = self._plan(in_hand, over, [lay_yaw], strict=False)
                if carry:
                    break
            if carry:
                break
        else:
            raise RuntimeError(f"no carry above {np.round(flat, 3)}")
        self.phase = "carry"
        rise = np.array([*lifted[:2], over[2]])
        if rise[2] > lifted[2] and self._plan(GRASP_POINT, rise, [yaw], strict=False):
            obs = yield from self._move(GRASP_POINT, rise, yaw, APPROACH_SPEED)
        obs = yield from self._move(
            in_hand, over, carry[0], TRAVEL_SPEED, goal=carry[1]
        )
        self.phase = "lay down"
        obs = yield from self._move(in_hand, flat, carry[0], APPROACH_SPEED)
        # Carried and laid down, the tile slides a few millimeters in the
        # jaws; tip it up by where it now sits, unless it slid out.
        obs = yield from self._hold(0.1)
        held = in_hand
        in_hand, in_hand_rot = self._in_hand(obs)
        if np.linalg.norm(in_hand - held) > GRASP_TOLERANCE:
            return obs, False
        self.phase = "tip up"
        obs = yield from self._tip_up(
            in_hand, in_hand_rot, target, math.pi / 2, STAND_TILT, TIP_TIME
        )
        # Its edge held on the pad, the tile also pivots in the jaws, so it can
        # end up leaning more than meant; tip it on by the difference. It can
        # also slip out, and the jaws then close on nothing.
        obs = yield from self._hold(0.2)
        if obs["q"][5] < GRIPPER_EMPTY:
            return obs, False
        lean = STAND_TILT
        excess = self._lean_of(obs) - STAND_TILT
        if excess > TIP_TOLERANCE:
            lean = max(STAND_TILT - excess, 0.0)
            obs = yield from self._tip_up(
                in_hand, in_hand_rot, target, STAND_TILT, lean, 0.8
            )
            obs = yield from self._hold(0.2)
        _, glyph_up = self._lean_pose(target, lean)
        orient = (in_hand_rot[:, 1], glyph_up)
        # Opened fast or wide at once, the moving jaw drags the tile along
        # and can tip it over; part the jaws a little, slowly, first.
        self.phase = "release"
        obs = yield from self._hold(0.6, GRIPPER_RELEASE)
        # The tile still rests on the fixed jaw; side off it so that nothing
        # holds the tile as it rocks upright, or drags it round on the way out.
        pos, rot = self.kin.gripper_pose(self._q)
        clear = pos + rot @ in_hand - rot[:, 0] * FIXED_JAW_CLEARANCE
        # Where the tipped-up pose leaves the wrist at its limit, backing out
        # holding it does not move; hold only the jaws' axis then, which lets
        # the gripper pitch about it, sweeping the fingers along the tile's
        # sides. Held where it can be, the pose disturbs the tile less.
        risen = clear + (0, 0, BACK_OUT)
        q, _ = self.kin.solve(in_hand, risen, orient, self._q)
        got, got_rot = self.kin.gripper_pose(q)
        if np.linalg.norm(got + got_rot @ in_hand - risen) > 0.005:
            orient = (np.array([1.0, 0.0, 0.0]), rot[:, 0])
        obs = yield from self._move(in_hand, clear, orient, APPROACH_SPEED)
        obs = yield from self._hold(0.5)
        # Once upright, the tile stands about 5 mm nearer the arm than it was
        # let go; backing straight toward it, the fixed jaw's tip catches its
        # side and twists it. Rising first keeps that clearance.
        self.phase = "back out"
        obs = yield from self._move(in_hand, risen, orient, APPROACH_SPEED)
        # Backing out toward the arm along the gripper's axis from here would
        # take elbow_flex past its 85 degree limit; held at the limit, the
        # jaws knocked the tile over in 5 of 20 episodes.
        # Rise well clear before the gripper turns to point down again: turning
        # low, its fingertips swept tiles lying between the arm and the target.
        for height in CLEAR_HEIGHTS:
            clear_top = np.array([*risen[:2], pad_top + height])
            q, ok = self.kin.solve(in_hand, clear_top, orient, self._q, 300)
            # Only on the arm's current branch: elsewhere the way up swings it.
            if clear_top[2] > risen[2] and ok and np.abs(q - self._q).max() < 1.0:
                obs = yield from self._move(
                    in_hand, clear_top, orient, APPROACH_SPEED, goal=q
                )
                break
        # Straight from here to READY, wrist_flex turns the fingers down
        # through the standing tile. Toward the zero pose they swing out and
        # up over it instead.
        self.phase = "clear"
        obs = yield from self._joint_move(np.array([self._q[0], 0, 0, 0, 0]), 1.0)
        return obs, True

    def _reachable(self, obs, offset):
        tile = self._tile(obs)
        tile_rot = rotation(tile[3:])
        above = tile[:3] + tile_rot @ offset + (0, 0, 0.04)
        return self._plan(GRASP_POINT, above, [yaw_of(tile_rot)], strict=False)

    def _quarter_turn(self, obs):
        """Pick the tile with the jaws along its -x, turn it a quarter turn
        and put it back, so the upright-glyph grasp comes within the wrist's
        reach."""
        tile = self._tile(obs)
        tile_yaw = yaw_of(rotation(tile[3:]))
        center = tile[:3]
        for turn in QUARTER_TURNS:
            above = center + (0, 0, 0.04)
            put = self._plan(
                GRASP_POINT, above, [tile_yaw + math.pi + turn], strict=False
            )
            regrasp = self._plan(GRASP_POINT, above, [tile_yaw + turn], strict=False)
            if put and regrasp:
                break
        else:
            raise RuntimeError("no quarter turn brings the grasp within reach")
        obs, _, above = yield from self._pick(obs, np.zeros(3), [tile_yaw + math.pi])
        self.phase = "quarter turn"
        obs = yield from self._move(
            GRASP_POINT, above, put[0], APPROACH_SPEED, goal=put[1]
        )
        obs = yield from self._move(GRASP_POINT, center, put[0], APPROACH_SPEED)
        obs = yield from self._hold(0.3, GRIPPER_OPEN)
        obs = yield from self._hold(0.2)
        obs = yield from self._move(GRASP_POINT, above, put[0], APPROACH_SPEED)
        return obs

    def _lean_pose(self, target, lean):
        """Tile center and glyph-up direction with the tile leaning `lean`
        from upright away from the arm, its bottom edge on that side resting
        on the pad; a quarter turn lies it flat, glyph's top pointing out.

        Let go leaning, it rocks back about that edge, which stays put: once
        upright, its center is half a thickness in from the edge, at target.
        """
        length, _, thickness = self.spec["tile_size_m"]
        pad_top = self.spec["standing_tile_center_z_m"] - length / 2
        out = target - self.kin.pan_axis
        out = np.array([*out / np.linalg.norm(out), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        glyph_up = math.cos(lean) * up + math.sin(lean) * out
        face = math.sin(lean) * up - math.cos(lean) * out
        edge = np.array([*(target + out[:2] * thickness / 2), pad_top + SET_DOWN_GAP])
        return edge + glyph_up * length / 2 + face * thickness / 2, glyph_up

    def _tip_up(self, in_hand, in_hand_rot, target, lean_from, lean_to, duration):
        """Tip the tile about its near bottom edge on the pad, from leaning
        lean_from to lean_to away from the arm."""
        steps = max(1, round(duration / self.dt))
        obs = None
        for i in range(1, steps + 1):
            lean = lean_from + min_jerk(i / steps) * (lean_to - lean_from)
            center, glyph_up = self._lean_pose(target, lean)
            q, _ = self.kin.solve(
                in_hand, center, (in_hand_rot[:, 1], glyph_up), self._q
            )
            self._step_to(q)
            obs = yield self._targets(self._gripper)
        return obs

    def _lean_of(self, obs):
        """How far the tile's glyph-up leans from vertical."""
        glyph_up = rotation(self._tile(obs)[3:])[:, 1]
        return math.acos(np.clip(glyph_up[2], -1.0, 1.0))

    def _solve(self, point, target, orient):
        radial = target[:2] - self.kin.pan_axis
        for seed in (self._q, READY, NEAR):
            seed = seed.copy()
            seed[0] = math.atan2(radial[1], radial[0])
            q, ok = self.kin.solve(point, target, orient, seed, iterations=300)
            if ok:
                return q
        return None


class StandEpisode(Episode):
    def __init__(self, stage, sim):
        super().__init__(stage, sim)
        self.spec = stage.GetRootLayer().customLayerData["tile_stand"]

    def make_policy(self):
        return StandTilePolicy(self.kin, self.spec)

    def result(self):
        return tile_standing(self.sim.pose(TILE), self.spec, self.kin.pan_axis)


def run_headless(args):
    rng = np.random.default_rng(args.seed)
    stage = open_scene(path=SCENE_STAND)
    successes, failures = 0, []
    for episode in range(args.episodes):
        # A fresh simulation per episode keeps episodes independent of each
        # other, so one seed replays the same.
        run = StandEpisode(stage, Sim(stage))
        tile_pos, tile_yaw = run.sample_tile(rng)
        run.reset(tile_pos, tile_yaw)
        steps, turned = 0, False
        try:
            while not run.policy.done and steps < args.max_seconds / FRAME_DT:
                run.step()
                turned |= run.policy.phase == "quarter turn"
                steps += 1
        except RuntimeError as error:
            run.policy.phase = f"error: {error}"
        run.sim.step(60)
        standing, details = run.result()
        successes += standing
        if not standing:
            failures.append(episode)
        print(
            f"episode {episode:3d} tile ({tile_pos[0]:+.3f}, {tile_pos[1]:+.3f}) "
            f"yaw {tile_yaw:+6.1f}{'  turned' if turned else '        '}  "
            f"{steps * FRAME_DT:4.1f} s  standing={standing!s:5s} "
            f"tilt {details['tilt_deg']:5.1f} deg  "
            f"face {details['face_error_deg']:+6.1f} deg  "
            f"off {details['position_error_m'] * 1000:5.1f} mm  "
            f"height {details['height_error_m'] * 1000:+6.2f} mm  "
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
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--duration", type=float, default=900)
    args = parser.parse_args()
    wp.init()
    wp.set_device("cpu")
    if args.headless:
        run_headless(args)
        return
    stage = open_scene(path=SCENE_STAND)
    sim = Sim(stage)
    view_episodes(
        stage,
        sim,
        StandEpisode(stage, sim),
        args,
        "SO-101 stand the tile | Newton CPU",
        "A4 黑色泡棉墊 2 mm，紅中每回合隨機擺放，要立在墊子中央、字面朝向手臂",
    )


if __name__ == "__main__":
    main()
