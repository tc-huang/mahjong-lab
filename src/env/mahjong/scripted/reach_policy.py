"""The scripted policy of the reach tasks, which demonstrates them: from
where the arm starts, to a waypoint over the target's face, straight down to
a hover over it, and still there until the episode ends. The first move is
free, in joint space; the descent keeps the tip on the line, planned back
up from the hover as MoveIt plans a grasp's approach.

Each episode draws its waypoint and hover heights uniformly, and its IK
starts, from a random stream of its own: a child of the episode's
SeedSequence, so the tiles laid out from the same seed are the same. Moves
switch on time, as ACT's scripted policies do; the goals carry the servo
feedforward. It runs on the arm's own Newton and MuJoCo models, not on the
engine running the scene. Points are in the arm's frame. Where each value
comes from: README_zh_hant.md, "Scripted policy".
"""

import math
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
HOVER_HEIGHT_M = (0.003, 0.008)
"""Over the face, inside the height band by the tip's measured error after
the feedforward."""
SPEED_FRACTION = 0.5
"""Of the servos' top speed, at which the fastest joint of a move peaks."""
DESCENT_STEP_M = 0.001
"""How far apart the descent's IK points are on its line: the task's
tolerances' resolution, as check_reach's grid."""
JUMP_RAD = math.radians(2)
"""Most a joint may turn between neighboring points of a descent solved in
one batch, as MoveIt's Cartesian paths bound theirs: about five times the
largest turn of descents solved point by point, 0.38 deg, and far short of
a change of configuration, tens of degrees."""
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
    qdd: np.ndarray
    """(steps, joints): how fast it is to speed up then."""
    waypoint_height: float
    hover_height: float
    hover: np.ndarray
    """(3,): where the tip is to hover, in the arm's frame."""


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

    def hovers(
        self, target: np.ndarray, rng: np.random.Generator, start: np.ndarray
    ) -> np.ndarray:
        """Poses, (n, joints), putting the tip at target, (3,), with nothing
        below it, solved from SEEDS starts, start first, the gripper closed
        in each; the nearest start in joint space first."""
        starts = self.kinematics.random_starts(rng, SEEDS)
        starts[0, :-1] = start[:-1]
        targets = np.tile(target, (SEEDS, 1))
        q = self.kinematics.solve(targets, starts)
        good = q[self.kinematics.check(targets, q)]
        return good[np.argsort(np.linalg.norm(good - start, axis=1))]

    def descent(
        self, q: np.ndarray, top: np.ndarray, bottom: np.ndarray
    ) -> np.ndarray | None:
        """Poses, (points, joints), putting the tip on the line from top
        down to bottom, (3,) each, every DESCENT_STEP_M, with nothing below
        bottom; None if there are none. Solved up from q at bottom, keeping
        the configuration the arm hovers in: every point at once from q,
        else, if that batch fails or turns a joint more than JUMP_RAD
        between neighbors, point by point, each from the one below."""
        points = max(2, math.ceil(np.linalg.norm(top - bottom) / DESCENT_STEP_M) + 1)
        targets = np.linspace(bottom, top, points)
        path = self.batched_descent(q, targets)
        if path is None:
            path = self.stepwise_descent(q, targets)
        return None if path is None else path[::-1]

    def batched_descent(self, q: np.ndarray, targets: np.ndarray) -> np.ndarray | None:
        """targets[1:] solved together from q, in one batch of SEEDS
        problems, which hovers' solver already holds."""
        if len(targets) > SEEDS:
            return None
        padded = np.concatenate(
            [targets, np.repeat(targets[-1:], SEEDS - len(targets), 0)]
        )
        starts = np.tile(q, (SEEDS, 1)).astype(np.float32)
        path = self.kinematics.solve(padded, starts)[: len(targets)]
        path[0] = q
        held = self.kinematics.check(targets, path, floor=targets[0][2]).all()
        if not held or np.abs(np.diff(path, axis=0)).max() > JUMP_RAD:
            return None
        return path

    def stepwise_descent(self, q: np.ndarray, targets: np.ndarray) -> np.ndarray | None:
        path = [q]
        for target in targets[1:]:
            pose = self.kinematics.solve(
                target[None], path[-1][None].astype(np.float32)
            )
            if not self.kinematics.check(target[None], pose, floor=targets[0][2])[0]:
                return None
            path.append(pose[0])
        return np.array(path)

    def reset(
        self,
        env_index: int,
        rng: np.random.Generator,
        start: np.ndarray,
        face: np.ndarray,
        normal: np.ndarray,
    ) -> Plan:
        """Plan an episode from the arm's joint positions start, (joints,),
        to the target's face, its center and its normal, both (3,), at
        heights drawn from rng."""
        waypoint_height = rng.uniform(*WAYPOINT_HEIGHT_M)
        hover_height = rng.uniform(*HOVER_HEIGHT_M)
        plan = self.plan(rng, start, face, normal, waypoint_height, hover_height)
        self.plans[env_index] = plan
        self.steps[env_index] = 0
        self.direction[env_index] = 0
        return plan

    def plan(
        self,
        rng: np.random.Generator,
        start: np.ndarray,
        face: np.ndarray,
        normal: np.ndarray,
        waypoint_height: float,
        hover_height: float,
    ) -> Plan:
        """The moves from start, (joints,), to waypoint_height above the
        target's face, its center and its normal both (3,), then straight
        down to hover_height above it; rng draws the IK's starts."""
        above = face + waypoint_height * normal
        target = face + hover_height * normal
        descent = next(
            (
                path
                for hover in self.hovers(target, rng, start)
                if (path := self.descent(hover, above, target)) is not None
            ),
            None,
        )
        if descent is None:
            raise RuntimeError(f"no pose descends from {above} to {target}")
        paths = (np.stack([start, descent[0]]), descent)
        moves = [
            min_jerk(path, steps_for(path, self.peak_speed, CONTROL_HZ), CONTROL_HZ)
            for path in paths
        ]
        return Plan(
            q=np.concatenate([q for q, _, _ in moves]),
            qd=np.concatenate([qd for _, qd, _ in moves]),
            qdd=np.concatenate([qdd for _, _, qdd in moves]),
            waypoint_height=waypoint_height,
            hover_height=hover_height,
            hover=target,
        )

    def act(self) -> np.ndarray:
        """Every environment's servo goals for this control step, (envs,
        joints); after its moves, an environment holds the last pose."""
        q = np.zeros_like(self.direction)
        qd = np.zeros_like(self.direction)
        qdd = np.zeros_like(self.direction)
        for env, plan in enumerate(self.plans):
            if plan is None:
                raise RuntimeError(f"environment {env} has no plan")
            step = self.steps[env]
            if step < len(plan.q):
                q[env], qd[env], qdd[env] = plan.q[step], plan.qd[step], plan.qdd[step]
            else:
                q[env] = plan.q[-1]
        self.direction = held_direction(qd, self.direction)
        self.steps += 1
        return self.feedforward(q, qd=qd, qdd=qdd, direction=self.direction)
