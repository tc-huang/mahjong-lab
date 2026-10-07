"""The scripted policy of the reach tasks, which demonstrates them: from
where the arm starts, to a waypoint over the target's face, straight down to
a hover over it, and still there until the episode ends.

Each episode draws its waypoint and hover heights uniformly, and its IK
starts, from a random stream of its own: a child of the episode's
SeedSequence, so the tiles laid out from the same seed are the same. Moves
switch on time, as ACT's scripted policies do; the goals carry the servo
feedforward. It runs on the arm's own Newton and MuJoCo models, not on the
engine running the scene. Points are in the arm's frame. Where each value
comes from: README_zh_hant.md, "Scripted policy".
"""

from dataclasses import dataclass

import numpy as np

from env.mahjong.layout import Layout
from env.mahjong.scripted.feedforward import ServoFeedforward
from env.mahjong.scripted.kinematics import SEEDS, ArmKinematics
from env.mahjong.scripted.trajectory import held_direction, min_jerk, steps_for
from env.mahjong.tasks.reach.spec import CONTROL_HZ

WAYPOINT_HEIGHT_M = (0.05, 0.10)
"""Over the face: ManiSkill PickCube's 5 cm to Isaac Lab's lift_cube_sm's
10 cm."""
GRIPPER_CLEARANCE_M = 0.010
"""How far over the face the gripper keeps at the waypoint: the top of the
task's height band."""
HOVER_HEIGHT_M = (0.002, 0.008)
"""Over the face, inside the height band by the tip's measured error after
the feedforward."""
SPEED_FRACTION = 0.5
"""Of the servos' top speed, at which the fastest joint of a move peaks."""
POLICY_STREAM = 1
"""The spawn key of the policy's stream within an episode's SeedSequence."""


def policy_rng(seed: int, env_index: int, episode_index: int) -> np.random.Generator:
    """The policy's own stream for an episode, apart from the layout's."""
    sequence = np.random.SeedSequence(
        [seed, env_index, episode_index], spawn_key=(POLICY_STREAM,)
    )
    return np.random.default_rng(sequence)


@dataclass
class Plan:
    q: np.ndarray
    """(steps, joints): where the arm is to be at the end of each step."""
    qd: np.ndarray
    """(steps, joints): how fast it is to move then."""
    waypoint_height: float
    hover_height: float


class ReachPolicy:
    def __init__(self, layout: Layout, num_envs: int, coulomb: bool):
        """coulomb: whether the engine running the scene has the servo's
        Coulomb friction, as Newton has and PhysX has not."""
        self.kinematics = ArmKinematics(layout, batch=SEEDS)
        self.feedforward = ServoFeedforward(self.kinematics, coulomb)
        self.peak_speed = SPEED_FRACTION * layout.arm_servo.max_velocity
        joints = len(self.kinematics.lower)
        self.plans: list[Plan | None] = [None] * num_envs
        self.steps = np.zeros(num_envs, dtype=int)
        self.direction = np.zeros((num_envs, joints))

    def solve(
        self,
        target: np.ndarray,
        rng: np.random.Generator,
        start: np.ndarray | None = None,
        floor: float | None = None,
    ) -> np.ndarray:
        """A pose putting the tip at target, (3,), from SEEDS starts, start
        first when given; floor as ArmKinematics.check takes it."""
        starts = self.kinematics.random_starts(rng, SEEDS)
        if start is not None:
            starts[0] = start
        targets = np.tile(target, (SEEDS, 1))
        q = self.kinematics.solve(targets, starts)
        good = np.flatnonzero(self.kinematics.check(targets, q, floor))
        if not len(good):
            raise RuntimeError(f"no pose puts the tip at {target}")
        return q[good[0]]

    def reset(
        self,
        env_index: int,
        rng: np.random.Generator,
        start: np.ndarray,
        face: np.ndarray,
        normal: np.ndarray,
    ) -> Plan:
        """Plan an episode from the arm's joint positions start, (joints,),
        to the target's face, its center and its normal, both (3,)."""
        waypoint_height = rng.uniform(*WAYPOINT_HEIGHT_M)
        hover_height = rng.uniform(*HOVER_HEIGHT_M)
        hover = self.solve(face + hover_height * normal, rng)
        waypoint = self.solve(
            face + waypoint_height * normal,
            rng,
            start=hover,
            floor=face[2] + GRIPPER_CLEARANCE_M,
        )
        moves = [
            min_jerk(a, b, steps_for(a, b, self.peak_speed, CONTROL_HZ), CONTROL_HZ)
            for a, b in ((start, waypoint), (waypoint, hover))
        ]
        plan = Plan(
            q=np.concatenate([q for q, _ in moves]),
            qd=np.concatenate([qd for _, qd in moves]),
            waypoint_height=waypoint_height,
            hover_height=hover_height,
        )
        self.plans[env_index] = plan
        self.steps[env_index] = 0
        self.direction[env_index] = 0
        return plan

    def act(self) -> np.ndarray:
        """Every environment's servo goals for this control step, (envs,
        joints); after its moves, an environment holds the last pose."""
        q = np.zeros_like(self.direction)
        qd = np.zeros_like(self.direction)
        for env, plan in enumerate(self.plans):
            if plan is None:
                raise RuntimeError(f"environment {env} has no plan")
            if self.steps[env] < len(plan.q):
                q[env], qd[env] = plan.q[self.steps[env]], plan.qd[self.steps[env]]
            else:
                q[env] = plan.q[-1]
        self.direction = held_direction(qd, self.direction)
        self.steps += 1
        return self.feedforward(q, qd, self.direction)
