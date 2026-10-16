"""Grasping again a tile the jaws closed on turned, around a learned policy.

The jaws are to close across the tile's 22 mm width. pi0.5 on the tray task
often came down with the wrist a quarter turn off and closed across the 29
mm length instead: a tile held so cannot drop into the 28 mm wide pocket and
rests tilted on its rim (experiments/mahjong/
v1_pi05_tray07_twos_split_vast_zh_hant.md). The gripper joint tells the two
apart once it settles on the tile: about 0.095 rad across the width, about
0.19 across the length, about -0.17 on nothing.

Regrasp watches each environment's gripper while the policy commands it
closed. Settled at a reading of TURNED for SETTLED_STEPS, it takes over: the
jaws open, the grasp point rises RISE_M, the gripper turns a quarter about
its fingers, the grasp point comes back down to where it was and the jaws
close again; then it hands back. Everything it plans comes from the arm's
own joint positions and model, as on the real arm: the grasp point where
the policy left it, the turn either way that the IK reaches within
DOWN_TOLERANCE_M and TURN_TOLERANCE_RAD (the arm's five joints cannot turn
the gripper about its fingers at a lean without moving the point a little),
preferring the one that keeps the wrist roll farther from its limits. Its goals carry the
servo feedforward, as the scripted policies' do. It takes over at most
TRIES times an episode.

Points are in the arm's frame; joints in SO101_JOINTS' order, radians.
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from env.mahjong.layout import Layout, read_grasp
from env.mahjong.scripted.feedforward import ServoFeedforward
from env.mahjong.scripted.grasp import GRIPPER_CLOSED, GRIPPER_OPEN
from env.mahjong.scripted.kinematics import ArmKinematics
from env.mahjong.scripted.reach_policy import SPEED_FRACTION
from env.mahjong.scripted.trajectory import held_direction, min_jerk, steps_for
from env.mahjong.tasks.reach.spec import CONTROL_HZ

TURNED = (0.14, 0.28)
"""The gripper's reading [rad] held on a tile closed across its length."""
COMMANDED_CLOSED = 0.05
"""A gripper goal [rad] at or below which the policy is closing the jaws."""
SETTLED_RAD = 0.004
"""Most the gripper reading moves in a step for it to count as settled."""
SETTLED_STEPS = 6
RISE_M = 0.03
"""How high the grasp point rises, jaws open, for the turn."""
DOWN_M = 0.002
"""Above where it was grasped, where the grasp point comes back down to."""
UP_TOLERANCE_M = 0.008
"""How far from its target the risen grasp point may end: it only clears."""
DOWN_TOLERANCE_M = 0.003
"""How far from where it was the grasp point may come back down: about the
5-joint arm's miss when turned at a lean, against the 3 mm the tile has on
each side of the pocket."""
TURN_TOLERANCE_RAD = math.radians(3)
OPEN_S = 0.3
CLOSE_S = 0.4
HOLD_S = 0.2
TRIES = 2
GRIPPER = -1


def hold(
    q: np.ndarray, steps: int, gripper: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """q held for steps, the gripper turning to gripper by minimum jerk."""
    path = np.stack([q, q])
    path[1, GRIPPER] = gripper
    return min_jerk(path, steps, CONTROL_HZ)


class Regrasp:
    """Takes environments over from a learned policy while it grasps again."""

    def __init__(self, layout: Layout, num_envs: int, coulomb: bool):
        """coulomb: whether the engine running the scene has the servo's
        Coulomb friction."""
        self.kinematics = ArmKinematics(layout, 2)
        self.feedforward = ServoFeedforward(self.kinematics, coulomb)
        self.point = np.array(read_grasp().grasp_point_in_gripper)
        self.peak_speed = SPEED_FRACTION * layout.arm_servo.max_velocity
        self.num_envs = num_envs
        self.plans: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [
            None
        ] * num_envs
        self.steps = np.zeros(num_envs, int)
        self.settled: np.ndarray = np.zeros(num_envs, int)
        self.tries = np.zeros(num_envs, int)
        self.done = np.zeros(num_envs, int)
        """Regrasps finished this episode."""
        self.last: np.ndarray = np.full(num_envs, np.nan)
        self.direction = np.zeros((num_envs, 6))

    def reset(self) -> None:
        """Every environment starts an episode."""
        self.plans = [None] * self.num_envs
        self.steps[:] = 0
        self.settled[:] = 0
        self.tries[:] = 0
        self.done[:] = 0
        self.last[:] = np.nan
        self.direction[:] = 0

    def taking_over(self) -> np.ndarray:
        return np.array([p is not None for p in self.plans])

    def __call__(
        self, q: np.ndarray, action: np.ndarray, active: np.ndarray
    ) -> np.ndarray:
        """The goals, (n, 6), the environments take this step: the policy's
        action, or this one's where it has taken over. q, (n, 6), the joint
        positions; active, (n,), the environments still in their episode."""
        goals = action.copy()
        grip = q[:, GRIPPER]
        still = np.abs(grip - self.last) < SETTLED_RAD
        self.last = grip.copy()
        turned = (grip > TURNED[0]) & (grip < TURNED[1])
        closing = action[:, GRIPPER] <= COMMANDED_CLOSED
        watch = active & ~self.taking_over() & still & turned & closing
        self.settled = np.where(watch, self.settled + 1, 0)
        for env in np.flatnonzero(
            (self.settled >= SETTLED_STEPS) & (self.tries < TRIES)
        ):
            self.tries[env] += 1
            self.settled[env] = 0
            self.plans[env] = self.plan(q[env])
            self.steps[env] = 0
            if self.plans[env] is not None:
                print(
                    f"[regrasp] env {env}: gripper {grip[env]:.3f} rad, grasping again",
                    flush=True,
                )
        for env in np.flatnonzero(self.taking_over()):
            plan = self.plans[env]
            assert plan is not None
            k = self.steps[env]
            pos, vel, acc = (part[k][None] for part in plan)
            self.direction[env] = held_direction(vel[0], self.direction[env])
            goals[env] = self.feedforward(pos, vel, acc, self.direction[env][None])[0]
            self.steps[env] += 1
            if self.steps[env] >= len(plan[0]):
                self.plans[env] = None
                self.done[env] += 1
        return goals

    def near(
        self, q: np.ndarray, targets: np.ndarray, rotations: Rotation, tolerance: float
    ) -> np.ndarray:
        """Whether each pose of q, (n, 6), puts the grasp point within
        tolerance [m] of its target, (n, 3), the gripper within
        TURN_TOLERANCE_RAD of its rotation, within the joint limits."""
        kin = self.kinematics
        origin, rotation = kin.gripper_pose(q.astype(np.float32))
        miss = np.linalg.norm(origin + rotation.apply(self.point) - targets, axis=-1)
        turn = (rotation.inv() * rotations).magnitude()
        within = np.all((q >= kin.lower) & (q <= kin.upper), axis=-1)
        return (miss < tolerance) & (turn < TURN_TOLERANCE_RAD) & within

    def plan(self, q0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Open, rise, turn a quarter about the fingers, come back down,
        close and hold, from q0; None where the IK reaches neither turn."""
        kin, point = self.kinematics, self.point
        q0 = q0.astype(np.float32)
        origin, rotation = kin.gripper_pose(q0[None])
        here = origin[0] + rotation[0].apply(point)
        up = here + [0.0, 0.0, RISE_M]
        down = here + [0.0, 0.0, DOWN_M]
        q_up = kin.solve_pose(point, up[None], rotation.as_quat()[:1], q0[None])
        if not self.near(q_up, up[None], rotation[:1], UP_TOLERANCE_M)[0]:
            return None
        turns = [
            rotation[0] * Rotation.from_euler("z", s * math.pi / 2) for s in (1, -1)
        ]
        quats = np.stack([t.as_quat() for t in turns])
        starts = np.repeat(q_up, 2, axis=0)
        starts[:, -2] += np.array([1, -1]) * math.pi / 2
        q_turn = kin.solve_pose(point, np.stack([up, up]), quats, starts)
        q_down = kin.solve_pose(point, np.stack([down, down]), quats, q_turn)
        both = Rotation.from_quat(quats)
        ok = self.near(q_turn, np.stack([up, up]), both, UP_TOLERANCE_M) & self.near(
            q_down, np.stack([down, down]), both, DOWN_TOLERANCE_M
        )
        if not ok.any():
            return None
        roll = -2
        room = np.minimum(
            q_down[:, roll] - kin.lower[roll], kin.upper[roll] - q_down[:, roll]
        )
        best = int(np.argmax(np.where(ok, room, -np.inf)))
        open_q = q0.copy()
        open_q[GRIPPER] = GRIPPER_OPEN
        parts = [hold(q0, math.ceil(OPEN_S * CONTROL_HZ), GRIPPER_OPEN)]
        for start, goal in (
            (open_q, q_up[0]),
            (q_up[0], q_turn[best]),
            (q_turn[best], q_down[best]),
        ):
            path = np.stack([start, goal]).astype(float)
            path[:, GRIPPER] = GRIPPER_OPEN
            parts.append(
                min_jerk(path, steps_for(path, self.peak_speed, CONTROL_HZ), CONTROL_HZ)
            )
        end = q_down[best].astype(float)
        end[GRIPPER] = GRIPPER_OPEN
        parts.append(hold(end, math.ceil(CLOSE_S * CONTROL_HZ), GRIPPER_CLOSED))
        end[GRIPPER] = GRIPPER_CLOSED
        parts.append(hold(end, math.ceil(HOLD_S * CONTROL_HZ), GRIPPER_CLOSED))
        return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))  # type: ignore[return-value]
