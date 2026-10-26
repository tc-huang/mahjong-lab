"""The scripted policy of the reach tasks, which demonstrates them: from
where the arm starts, to a waypoint over the target's face, straight down to
a hover over it, and still there until the episode ends. The first move is
free, in joint space; the descent keeps the tip on the line, planned back
up from the hover as MoveIt plans a grasp's approach. A policy made to
perturb pushes the arm off its hover and back (scripted.perturbation),
labeling each step with the goals it would have sent unpushed.

Each episode draws its waypoint and hover heights uniformly, and its IK
starts, from a random stream of its own: a child of the episode's
SeedSequence, so the tiles laid out from the same seed are the same. Moves
switch on time, as ACT's scripted policies do; the goals carry the servo
feedforward. It runs on the arm's own Newton and MuJoCo models, not on the
engine running the scene. Points are in the arm's frame. Where each value
comes from: docs/scripted_policy.md.
"""

import math
from dataclasses import dataclass

import numpy as np

from mahjong_lab.assets import SO101_JOINTS
from mahjong_lab.layout import Layout
from mahjong_lab.scripted.feedforward import ServoFeedforward
from mahjong_lab.scripted.kinematics import FLOAT_TOLERANCE, SEEDS, ArmKinematics
from mahjong_lab.scripted.perturbation import (
    PUSHES,
    Perturbation,
    Push,
    draw_push,
    timeline,
)
from mahjong_lab.scripted.trajectory import held_direction, min_jerk, steps_for
from mahjong_lab.tasks.common.spec import CONTROL_HZ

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
PUSH_DRAWS = 16
"""Draws of a push before it is left out, each failing when its line leaves
the arm's reach or limits or puts anything below the hover."""
ROLL = SO101_JOINTS.index("wrist_roll")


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
    face: np.ndarray
    """(3,): the center of the target's face, in the arm's frame."""
    hover: np.ndarray
    """(3,): where the tip is to hover, in the arm's frame."""
    perturbation: Perturbation | None = None

    def at(self, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where the arm is to be at the end of step, how fast it moves and
        speeds up, (joints,) each; still at the last pose after the moves."""
        if step < len(self.q):
            return self.q[step], self.qd[step], self.qdd[step]
        return self.q[-1], np.zeros_like(self.q[-1]), np.zeros_like(self.q[-1])

    def pushed_at(self, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """As at, but where a push takes the arm while one is under way."""
        p = self.perturbation
        if p is None or not p.start <= step < p.end:
            return self.at(step)
        return p.q[step - p.start], p.qd[step - p.start], p.qdd[step - p.start]

    @property
    def judged_from(self) -> int:
        """The step from which the episode's success is judged: once the
        pushes are over, from the start without them."""
        return 0 if self.perturbation is None else self.perturbation.end


class ReachPolicy:
    def __init__(
        self, layout: Layout, num_envs: int, coulomb: bool, perturb: bool = False
    ):
        """coulomb: whether the engine running the scene has the servo's
        Coulomb friction, as Newton has and PhysX has not. perturb: whether
        to push the arm off each hover and back."""
        self.kinematics = ArmKinematics(layout, batch=SEEDS)
        self.feedforward = ServoFeedforward(self.kinematics, coulomb)
        self.peak_speed = SPEED_FRACTION * layout.arm_servo.max_velocity
        self.perturb = perturb
        joints = len(self.kinematics.lower)
        self.plans: list[Plan | None] = [None] * num_envs
        self.steps = np.zeros(num_envs, dtype=int)
        self.direction = np.zeros((num_envs, joints))
        self.pushed_direction = np.zeros((num_envs, joints))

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
        heights drawn from rng, then its pushes if the policy perturbs."""
        waypoint_height = rng.uniform(*WAYPOINT_HEIGHT_M)
        hover_height = rng.uniform(*HOVER_HEIGHT_M)
        plan = self.plan(rng, start, face, normal, waypoint_height, hover_height)
        if self.perturb:
            plan.perturbation = self.perturbation(rng, plan, normal)
        self.plans[env_index] = plan
        self.steps[env_index] = 0
        self.direction[env_index] = 0
        self.pushed_direction[env_index] = 0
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
            face=face,
            hover=target,
        )

    def perturbation(
        self, rng: np.random.Generator, plan: Plan, normal: np.ndarray
    ) -> Perturbation:
        """Pushes off plan's hover, over a face whose normal is normal, (3,),
        from the step its moves end; each push is drawn from rng until its
        line holds, or left out after PUSH_DRAWS draws."""
        hover = plan.q[-1]
        pushes, paths = [], []
        for _ in range(rng.integers(PUSHES[0], PUSHES[1] + 1)):
            for _ in range(PUSH_DRAWS):
                push = draw_push(rng, normal, plan.hover_height)
                path = self.push_path(hover, plan.hover, push)
                if path is not None:
                    pushes.append(push)
                    paths.append(path)
                    break
        q, qd, qdd = timeline(pushes, paths, hover, self.peak_speed, CONTROL_HZ)
        return Perturbation(len(plan.q), q, qd, qdd)

    def push_path(
        self, q: np.ndarray, hover: np.ndarray, push: Push
    ) -> np.ndarray | None:
        """Poses, (points, joints), from q, which puts the tip at hover,
        (3,), moving it straight to hover + push.offset, wrist_roll turning
        by push.roll on the way; None if a pose leaves the limits or puts
        anything below the hover."""
        path = self.descent(q, hover + push.offset, hover)
        if path is None:
            return None
        path = path[::-1].copy()
        path[:, ROLL] += push.roll * np.linspace(0.0, 1.0, len(path))
        _, lowest = self.kinematics.forward(path)
        within = np.all(
            (path >= self.kinematics.lower - FLOAT_TOLERANCE)
            & (path <= self.kinematics.upper + FLOAT_TOLERANCE)
        )
        return path if within and lowest.min() >= hover[2] - FLOAT_TOLERANCE else None

    def select_action(self) -> np.ndarray:
        """Every environment's servo goals for this control step, (envs,
        joints): the demonstration's own, which label the step; after its
        moves, an environment holds the last pose. pushed gives what the
        servos are sent."""
        n, joints = self.direction.shape
        intended = np.zeros((3, n, joints))
        for env, plan in enumerate(self.plans):
            if plan is None:
                raise RuntimeError(f"environment {env} has no plan")
            intended[:, env] = plan.at(self.steps[env])
        self.direction = held_direction(intended[1], self.direction)
        self.steps += 1
        q, qd, qdd = intended
        return self.feedforward(q, qd, qdd, direction=self.direction)

    def pushed(self) -> np.ndarray:
        """The servo goals, (envs, joints), to send for the step
        select_action has just given: a push's while one is under way.
        When the policy perturbs, they follow the pushes' own direction of
        motion, so they may differ from the step's goals after a push and
        are to be asked for every step; else they are the step's goals."""
        n, joints = self.direction.shape
        taken = np.zeros((3, n, joints))
        for env, plan in enumerate(self.plans):
            if plan is None:
                raise RuntimeError(f"environment {env} has no plan")
            taken[:, env] = plan.pushed_at(self.steps[env] - 1)
        q, qd, qdd = taken
        if not self.perturb:
            return self.feedforward(q, qd, qdd, direction=self.direction)
        self.pushed_direction = held_direction(qd, self.pushed_direction)
        return self.feedforward(q, qd, qdd, direction=self.pushed_direction)
