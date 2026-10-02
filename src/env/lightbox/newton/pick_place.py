"""Scripted pick-and-place policy for assets/scenes/lightbox/scene.usda.

Each episode drops the mahjong tile at a random position and yaw on the
reachable part of the foam pad. The policy reads the tile and tray poses from
the simulator, grasps the tile top-down across its 22 mm width, lifts it, and
lowers it into the tray's pocket, where tile_seated() judges the result.

The action is the six SO-101 joint position targets, in the order of the
MuJoCo actuators (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex,
wrist_roll, gripper), the same space as the LeRobot SO-101 follower.

--headless runs --episodes episodes, also drawing the tray pose from its
tray_randomization customData, and asserts the success rate. Without it the
policy loops in the Viser viewer with the tray where scene.usda puts it.
"""

import argparse
import math
import time

import mujoco
import numpy as np
import warp as wp
from pxr import Gf, UsdGeom

from env.lightbox.newton.scene import (
    FRAME_DT,
    JOINTS,
    SCENE,
    CameraFeeds,
    Cameras,
    ServoFeedforward,
    Sim,
    make_viewer,
    open_scene,
    prim_pose,
    rotation,
    tile_seated,
    yaw_quat,
)

GRIPPER_BODY = "/Scene/SO101/Geometry/base/shoulder/upper_arm/lower_arm/wrist/gripper"
TILE = "/Scene/Mahjong"
# Gripper joint targets in radians. At 0.35 the jaw tips are about 45 mm apart;
# the closed target is the joint's lower limit, so the servo squeezes the tile
# at its force limit.
GRIPPER_OPEN = 0.35
GRIPPER_CLOSED = -0.17
# Letting go of a standing tile, the jaws only part about 3 mm from it.
GRIPPER_RELEASE = 0.10
# Letting go in the tray's pocket, the moving jaw opens about 7 mm into the
# finger relief. The arm's soft servos give way as the jaw drags the tile:
# opened only to GRIPPER_RELEASE, the tile, turned in the pocket's clearance,
# stayed wedged between the fingertips and came out with them, 5 of 6
# episodes. 0.12 and 0.14 both let go of it, 6 of 6; wider than about 0.15
# would reach the relief's back wall.
POCKET_RELEASE = 0.13
# In the gripper body frame the fingers point along -z and the moving jaw
# closes along -x toward the fixed jaw, whose inner face is at x = -8 mm. The
# grasp point puts the tile center 4 mm clear of that face and the lowest
# fingertip collider 2.4 mm above the pad.
GRASP_POINT = np.array([0.007, 0.0, -0.098])
# Height of the tile center above where it is picked and placed, on the way in
# and out. Higher, and the wrist_flex limit cuts the top-down reach short: at
# the far edge of the pick region, and over the tray, which sits close to the
# base.
PICK_HOVER = 0.04
PLACE_HOVER = 0.025
# Arm joints of top-down poses, used as IK seeds: READY above the pad's near
# edge, where each episode starts, and NEAR over the tray, with the upper arm
# leaning back.
READY = np.radians([0.0, 0.0, 3.0, 87.0, 0.0])
NEAR = np.radians([0.0, -60.0, 73.0, 76.0, 0.0])
# The tile is let go resting on the pocket floor, already inside the pocket.
# It still follows the opening moving jaw about 2 mm sideways, which the 3 mm
# clearance across the pocket absorbs. The place aims this far below the
# floor, so the soft servos press it there: they stop short of their goals by
# up to their friction over kp, about 0.6 degrees a joint.
RELEASE_GAP = -0.0015
# The tray's finger reliefs stop at a ledge 4 mm above the pocket floor, so the
# fingertips must hold the tile at least that high (scripts/lightbox/build_trays.py).
# GRASP_POINT puts them 2.4 mm above its bottom face; the pick grasps this far
# above the tile center instead. Grasped lower, the jaws came down on the
# ledges and held the tile 1.4 mm above the floor; the stiff servos this
# policy was first written for had pushed it down past them.
POCKET_GRASP_RAISE = 0.005
TRAVEL_SPEED = 0.15
APPROACH_SPEED = 0.05
MIN_MOVE_TIME = 0.4
# Largest joint change per FRAME_DT in a Cartesian move, in radians. An IK
# step past BRANCH_JUMP means IK left the arm's current branch for another;
# the arm holds rather than swing across the scene. A policy acting every dt
# scales both by dt / FRAME_DT.
MAX_JOINT_STEP = 0.1
BRANCH_JUMP = 0.3
# Tile center sampling: inside the pad by the tile's half diagonal plus 2 mm,
# and within this distance of the shoulder_pan axis. Top-down grasps with
# PICK_HOVER solve out to 0.25 m; this keeps 1 cm in hand.
PAD_MARGIN = 0.0203
MAX_REACH = 0.24


def top_down(yaw):
    """Gripper orientation pointing its fingers down, its x axis at yaw."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def yaw_of(rot):
    return math.atan2(rot[1, 0], rot[0, 0])


def rotation_log(rot):
    """Axis-angle vector of a rotation matrix."""
    quat, vector = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(quat, rot.flatten())
    mujoco.mju_quat2Vel(vector, quat, 1.0)
    return vector


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return s**3 * (10 - 15 * s + 6 * s * s)


class Kinematics:
    """Forward and inverse kinematics of the arm on the solver's MuJoCo model."""

    def __init__(self, sim):
        self.model = sim.solver.mj_model
        self.data = mujoco.MjData(self.model)
        joints = self.model.actuator_trnid[:, 0]
        names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints
        ]
        assert all(n.endswith(f"_{j}") for n, j in zip(names, JOINTS)), names
        self.qpos = self.model.jnt_qposadr[joints]
        self.dof = self.model.jnt_dofadr[joints[:5]]
        self.lower, self.upper = self.model.jnt_range[joints[:5]].T
        self.body = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, GRIPPER_BODY.replace("/", "_")
        )
        self._set(np.zeros(5))
        self.pan_axis = self.data.xanchor[joints[0]][:2].copy()

    def _set(self, q):
        self.data.qpos[self.qpos[:5]] = q[:5]
        mujoco.mj_kinematics(self.model, self.data)

    def gripper_pose(self, q):
        self._set(q)
        return (
            self.data.xpos[self.body].copy(),
            self.data.xmat[self.body].reshape(3, 3).copy(),
        )

    def solve(self, point, target_pos, target_rot, seed, iterations=100):
        """Arm joints putting the gripper-frame point at target_pos, oriented as
        target_rot; returns (q, converged).

        target_rot is a rotation matrix, or (vector, direction) to only turn a
        gripper-frame vector onto a world direction and leave the turn about
        it free: with five joints, a full orientation is reachable only where
        it agrees with the plane of the arm.
        """
        q = np.array(seed[:5], dtype=float)
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for _ in range(iterations):
            pos, rot = self.gripper_pose(q)
            if isinstance(target_rot, tuple):
                vector, direction = target_rot
                turn = np.cross(rot @ vector, direction)
            else:
                turn = rotation_log(target_rot @ rot.T)
            error = np.concatenate([target_pos - (pos + rot @ point), turn])
            if np.linalg.norm(error[:3]) < 1e-4 and np.linalg.norm(error[3:]) < 1e-3:
                return q, True
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_jac(
                self.model, self.data, jacp, jacr, pos + rot @ point, self.body
            )
            jac = np.vstack([jacp[:, self.dof], jacr[:, self.dof]])
            step = np.linalg.solve(jac.T @ jac + 1e-4 * np.eye(5), jac.T @ error)
            q = np.clip(q + step, self.lower, self.upper)
        return q, False


class ScriptedPolicy:
    """A scripted policy: a generator from observations to joint targets.

    Observations are a dict with "q" (the six joint positions) and "tile" (a
    Newton transform: px, py, pz, qx, qy, qz, qw), plus what the task adds.
    act() returns the six servo goals; done turns True once the arm is back at
    its start pose. Subclasses write the script in _run(), as the joint
    positions the arm should reach; act() offsets the arm joints' goals by
    ServoFeedforward, so the soft servos reach them. The gripper's goal is
    sent as planned: closing, it is meant to fall short and squeeze.
    """

    def __init__(self, kinematics, dt=FRAME_DT):
        self.kin = kinematics
        self.dt = dt
        self.done = False
        self.phase = "start"
        self._script = None
        self._feedforward = ServoFeedforward(kinematics.model)
        self._planned = None

    def act(self, obs):
        if self._script is None:
            self._script = self._run(obs)
            planned = next(self._script)
        else:
            planned = self._script.send(obs)
        velocity = (
            np.zeros_like(planned)
            if self._planned is None
            else (planned - self._planned) / self.dt
        )
        self._planned = np.array(planned, dtype=float)
        goals = self._feedforward(self._planned, velocity)
        goals[5] = self._planned[5]
        return goals

    def _run(self, obs):
        raise NotImplementedError

    def _tile(self, obs):
        """The pose of the tile being handled."""
        return np.asarray(obs["tile"], dtype=float)

    def _begin(self, obs):
        start = np.array(obs["q"], dtype=float)
        self._q = start[:5].copy()
        self._gripper = start[5]
        self._last = start.copy()
        return start

    def _finish(self, start):
        self.phase = "home"
        yield from self._joint_move(start[:5], 1.0, GRIPPER_OPEN)
        self.phase = "done"
        self.done = True
        while True:
            yield self._last

    def _pick(self, obs, offset, yaws):
        """Grasp the tile top-down with GRASP_POINT at its tile-frame offset
        and lift it; returns (obs, yaw, above), above being where it lifted to.
        """
        tile = self._tile(obs)
        center = tile[:3] + rotation(tile[3:]) @ offset
        above = center + (0, 0, PICK_HOVER)
        yaw, goal = self._plan(GRASP_POINT, above, yaws)
        self.phase = "approach"
        obs = yield from self._move(
            GRASP_POINT, above, yaw, TRAVEL_SPEED, GRIPPER_OPEN, goal=goal
        )
        self.phase = "descend"
        obs = yield from self._move(GRASP_POINT, center, yaw, APPROACH_SPEED)
        self.phase = "grasp"
        obs = yield from self._hold(0.4, GRIPPER_CLOSED)
        obs = yield from self._hold(0.2)
        self.phase = "lift"
        obs = yield from self._move(GRASP_POINT, above, yaw, APPROACH_SPEED)
        obs = yield from self._hold(0.2)
        return obs, yaw, above

    def _in_hand(self, obs):
        """The tile's center and rotation in the gripper frame.

        Place by where the tile actually sits in the hand, not where the grasp
        aimed: the jaws push it against the fixed jaw as they close.
        """
        pos, rot = self.kin.gripper_pose(np.array(obs["q"], dtype=float))
        tile = self._tile(obs)
        return rot.T @ (tile[:3] - pos), rot.T @ rotation(tile[3:])

    def _plan(self, point, target, yaws, strict=True):
        """Top-down joint solution at target over the candidate gripper yaws and
        a few seeds; returns (yaw, q), or None if not strict and none solves.

        Prefers the wrist camera mount, on the gripper's +y side, facing away
        from the base: over the tray, facing in, it hits the shoulder housing.
        Among those, the least wrist roll.
        """
        radial = target[:2] - self.kin.pan_axis
        radial /= np.linalg.norm(radial)
        best = None
        for yaw in yaws:
            for seed in (self._q, READY, NEAR):
                seed = seed.copy()
                seed[0] = math.atan2(radial[1], radial[0])
                q, ok = self.kin.solve(point, target, top_down(yaw), seed)
                if not ok:
                    continue
                facing_in = self.kin.gripper_pose(q)[1][:2, 1] @ radial < 0
                cost = (facing_in, abs(q[4]))
                if best is None or cost < best[0]:
                    best = cost, wrap(yaw), q
        if best is None:
            if strict:
                raise RuntimeError(f"no top-down solution at {np.round(target, 3)}")
            return None
        return best[1:]

    def _step_to(self, q):
        """Move the arm targets toward q, at most MAX_JOINT_STEP per joint and
        FRAME_DT, unless q is on another IK branch."""
        step = q - self._q
        frames = self.dt / FRAME_DT
        if np.abs(step).max() <= BRANCH_JUMP * frames:
            limit = MAX_JOINT_STEP * frames
            self._q = self._q + np.clip(step, -limit, limit)

    def _targets(self, gripper):
        self._last = np.array([*self._q, gripper])
        return self._last

    def _move(self, point, target, orient, speed, gripper=None, goal=None):
        """Straight line of a gripper-frame point, min-jerk timed.

        orient is a gripper yaw, pointing the fingers down and turning to that
        yaw along the way, or a (vector, direction) pair for Kinematics.solve,
        held throughout. With goal, the joint solution at target, IK at each
        step starts from the joint-space blend toward it, which keeps long
        moves on its branch.
        """
        pos, rot = self.kin.gripper_pose(self._q)
        start = pos + rot @ point
        turn = 0.0
        if not isinstance(orient, tuple):
            start_yaw = yaw_of(rot)
            turn = wrap(orient - start_yaw)
            if goal is not None:
                # Turn the way the joint-space blend to goal turns, which may be
                # the long way round; the short way can run the wrist roll into
                # its limit.
                yaws = [
                    yaw_of(self.kin.gripper_pose(self._q + f * (goal - self._q))[1])
                    for f in np.linspace(0.0, 1.0, 25)
                ]
                blend = np.unwrap(yaws)[-1] - yaws[0]
                turn = blend + wrap(orient - start_yaw - blend)
        distance = np.linalg.norm(target - start)
        duration = max(distance / speed, abs(turn) / 1.5, MIN_MOVE_TIME)
        steps = max(1, round(duration / self.dt))
        grip_from = self._gripper
        grip_to = grip_from if gripper is None else gripper
        q_start = self._q.copy()
        obs = None
        for i in range(1, steps + 1):
            s = min_jerk(i / steps)
            seed = self._q if goal is None else q_start + s * (goal - q_start)
            aim = (
                orient if isinstance(orient, tuple) else top_down(start_yaw + s * turn)
            )
            q, _ = self.kin.solve(point, start + s * (target - start), aim, seed)
            self._step_to(q)
            obs = yield self._targets(grip_from + s * (grip_to - grip_from))
        self._gripper = grip_to
        return obs

    def _hold(self, duration, gripper=None):
        grip_from = self._gripper
        grip_to = grip_from if gripper is None else gripper
        steps = max(1, round(duration / self.dt))
        obs = None
        for i in range(1, steps + 1):
            s = min_jerk(i / steps)
            obs = yield self._targets(grip_from + s * (grip_to - grip_from))
        self._gripper = grip_to
        return obs

    def _joint_move(self, target, duration, gripper=None):
        start = self._q.copy()
        grip_from = self._gripper
        grip_to = grip_from if gripper is None else gripper
        steps = max(1, round(duration / self.dt))
        obs = None
        for i in range(1, steps + 1):
            s = min_jerk(i / steps)
            self._q = start + s * (target - start)
            obs = yield self._targets(grip_from + s * (grip_to - grip_from))
        self._gripper = grip_to
        return obs


class PickPlacePolicy(ScriptedPolicy):
    """Pick the tile off the pad and seat it in the tray's pocket.

    Observations add "tray", the tray's Newton transform; tray_spec is its
    tile_tray customData.
    """

    def __init__(self, kinematics, tray_spec, dt=FRAME_DT):
        super().__init__(kinematics, dt)
        self.spec = tray_spec

    def _run(self, obs):
        start = self._begin(obs)
        self.phase = "ready"
        obs = yield from self._joint_move(READY, 1.0, GRIPPER_OPEN)
        tile_yaw = yaw_of(rotation(self._tile(obs)[3:]))
        # Close the jaws across the tile's width, its x axis.
        obs, yaw, above = yield from self._pick(
            obs,
            np.array([0.0, 0.0, POCKET_GRASP_RAISE]),
            [tile_yaw, tile_yaw + math.pi],
        )

        in_hand, in_hand_rot = self._in_hand(obs)
        tray = np.asarray(obs["tray"], dtype=float)
        tray_rot = rotation(tray[3:])
        seated = tray[:3] + tray_rot @ (
            0.0,
            0.0,
            self.spec["seated_tile_center_z_m"] + RELEASE_GAP,
        )
        # The tile's long side (its y) along the pocket's long axis (tray x),
        # either way round.
        place_yaw = yaw_of(tray_rot) - math.pi / 2 - yaw_of(in_hand_rot)
        above = seated + (0, 0, PLACE_HOVER)
        yaw, goal = self._plan(in_hand, above, [place_yaw, place_yaw + math.pi])
        self.phase = "transfer"
        obs = yield from self._move(in_hand, above, yaw, TRAVEL_SPEED, goal=goal)
        self.phase = "lower"
        obs = yield from self._move(in_hand, seated, yaw, APPROACH_SPEED)
        obs = yield from self._hold(0.2)
        self.phase = "release"
        obs = yield from self._hold(0.3, POCKET_RELEASE)
        obs = yield from self._hold(0.3)
        self.phase = "retreat"
        obs = yield from self._move(in_hand, above, yaw, APPROACH_SPEED)
        yield from self._finish(start)


class Episode:
    """The scene in Newton with a scripted policy acting on it."""

    # The tile whose resting height sample_tile() lays tiles down at.
    tile = TILE

    def __init__(self, stage, sim):
        self.sim = sim
        self.kin = Kinematics(sim)
        labels = sim.model.joint_label
        q_start = sim.model.joint_q_start.numpy()
        self.q_index = [
            q_start[next(i for i, l in enumerate(labels) if l.endswith(f"/{j}"))]
            for j in JOINTS
        ]
        pad = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_]).ComputeWorldBound(
            stage.GetPrimAtPath("/Scene/FoamPad")
        )
        pad = pad.ComputeAlignedRange()
        self.pad_min = np.array(pad.GetMin())[:2] + PAD_MARGIN
        self.pad_max = np.array(pad.GetMax())[:2] - PAD_MARGIN

    def sample_tile(self, rng):
        """A tile pose on the pad, inside the reachable region, at any yaw."""
        tile_z = self.sim.pose(self.tile)[2]
        while True:
            xy = rng.uniform(self.pad_min, self.pad_max)
            if np.linalg.norm(xy - self.kin.pan_axis) <= MAX_REACH:
                yaw = rng.uniform(-180.0, 180.0)
                return np.array([*xy, tile_z]), yaw

    def make_policy(self):
        raise NotImplementedError

    def reset_random(self, rng):
        self.reset(*self.sample_tile(rng))

    def reset(self, tile_pos, tile_yaw_deg):
        self.sim.reset()
        self.sim.control.joint_target_q.assign(self.sim.model.joint_q)
        self.sim.place(TILE, tile_pos, yaw_quat(tile_yaw_deg))
        self.sim.step(10)
        self.policy = self.make_policy()

    def observe(self):
        q = self.sim.state.joint_q.numpy()
        return {"q": q[self.q_index], "tile": self.sim.pose(TILE)}

    def step(self):
        # The imported actuators track joint_target_q, not control.mujoco.ctrl.
        targets = self.sim.control.joint_target_q.numpy()
        targets[self.q_index] = self.policy.act(self.observe())
        self.sim.control.joint_target_q.assign(targets)
        self.sim.step()

    def result(self):
        """(success, details)."""
        raise NotImplementedError


class PickPlaceEpisode(Episode):
    def __init__(self, stage, sim):
        super().__init__(stage, sim)
        self.tray = prim_pose(stage, "/Scene/Tray")
        self.spec = stage.GetPrimAtPath("/Scene/Tray").GetCustomDataByKey("tile_tray")

    def make_policy(self):
        return PickPlacePolicy(self.kin, self.spec)

    def observe(self):
        return {**super().observe(), "tray": self.tray}

    def result(self):
        return tile_seated(self.sim.pose(TILE), self.tray, self.spec)


def with_tray_at(stage, x, y):
    tray = UsdGeom.Xformable(stage.GetPrimAtPath("/Scene/Tray"))
    translate = next(
        op
        for op in tray.GetOrderedXformOps()
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
    )
    translate.Set(Gf.Vec3d(x, y, translate.Get()[2]))


def run_headless(args):
    rng = np.random.default_rng(args.seed)
    successes, failures = 0, []
    for episode in range(args.episodes):
        stage = open_scene(args.tray, SCENE)
        bounds = stage.GetPrimAtPath("/Scene/Tray").GetCustomDataByKey(
            "tray_randomization"
        )
        with_tray_at(
            stage, rng.uniform(*bounds["x_range_m"]), rng.uniform(*bounds["y_range_m"])
        )
        run = PickPlaceEpisode(stage, Sim(stage))
        tile_pos, tile_yaw = run.sample_tile(rng)
        run.reset(tile_pos, tile_yaw)
        steps = 0
        while not run.policy.done and steps < args.max_seconds / FRAME_DT:
            run.step()
            steps += 1
        run.sim.step(30)
        seated, details = run.result()
        tile = run.sim.pose(TILE)
        offset = rotation(run.tray[3:]).T @ (tile[:3] - run.tray[:3])
        successes += seated
        if not seated:
            failures.append(episode)
        print(
            f"episode {episode:3d} tile ({tile_pos[0]:+.3f}, {tile_pos[1]:+.3f}) "
            f"yaw {tile_yaw:+6.1f}  tray ({run.tray[0]:+.3f}, {run.tray[1]:+.3f})  "
            f"{steps * FRAME_DT:4.1f} s  seated={seated!s:5s} "
            f"in tray ({offset[0] * 1000:+5.1f}, {offset[1] * 1000:+5.1f}) mm "
            f"height {details['height_error_m'] * 1000:+6.2f} mm "
            f"tilt {details['tilt_deg']:4.1f} deg  phase={run.policy.phase}",
            flush=True,
        )
    rate = successes / args.episodes
    print(f"success {successes}/{args.episodes} ({rate:.0%}); failed: {failures}")
    assert rate >= args.min_success, (
        f"success rate {rate:.0%} below {args.min_success:.0%}"
    )


def view_episodes(stage, sim, run, args, label, pad_note):
    """Loop episodes of run in the Viser viewer until it closes or times out."""
    rng = np.random.default_rng(args.seed)
    viewer = make_viewer(stage, sim, args.port, label, pad_note)
    status = viewer._server.gui.add_markdown("")
    feeds = CameraFeeds(viewer._server, Cameras(stage, sim))
    successes = episodes = frames = 0
    start = time.monotonic()
    try:
        while viewer.is_running() and time.monotonic() - start < args.duration:
            run.reset_random(rng)
            steps, settle = 0, 0
            # Keep showing the result for a second after the policy is done.
            while viewer.is_running() and settle < 60:
                tick = time.monotonic()
                if run.policy.done or steps >= args.max_seconds / FRAME_DT:
                    sim.step()
                    settle += 1
                else:
                    run.step()
                    steps += 1
                frames += 1
                feeds.update(frames * FRAME_DT)
                status.content = (
                    f"第 {episodes + 1} 回合：`{run.policy.phase}`，"
                    f"{steps * FRAME_DT:.1f} s\n\n"
                    f"成功 {successes} / {episodes}"
                )
                viewer.begin_frame(tick - start)
                viewer.log_state(sim.state)
                viewer.end_frame()
                time.sleep(max(0.0, FRAME_DT - (time.monotonic() - tick)))
            episodes += 1
            successes += run.result()[0]
    finally:
        viewer.close()


def run_viewer(args):
    stage = open_scene(args.tray, SCENE)
    sim = Sim(stage)
    view_episodes(
        stage,
        sim,
        PickPlaceEpisode(stage, sim),
        args,
        "SO-101 pick and place | Newton CPU",
        "A4 黑色泡棉墊 2 mm，紅中每回合隨機擺在手臂搆得到的範圍內",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-success", type=float, default=0.9)
    parser.add_argument("--max-seconds", type=float, default=20.0)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--duration", type=float, default=900)
    parser.add_argument("--tray", choices=("rect_5x3mm", "round_5mm"), default=None)
    args = parser.parse_args()
    wp.init()
    wp.set_device("cpu")
    if args.headless:
        run_headless(args)
    else:
        run_viewer(args)


if __name__ == "__main__":
    main()
