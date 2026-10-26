"""The scripted policies' base classes. ScriptedPolicy is what every
scripted policy of the arm holds and moves with: its kinematics and servo
feedforward, the free moves' peak speed, each environment's step and
direction of motion, and the free and straight moves. PlannedPolicy is a
ScriptedPolicy that plans each episode as a timetable as it begins, a
StepPlan, and acts by stepping along it; made to perturb, it pushes the arm
off the plan's hovers (scripted.perturbation). The reach and tray policies
are PlannedPolicies; the stand policy plans segment by segment instead.

Neither class names reset or select_action as abstract: what an episode is
planned from differs by task, and a segmented policy's select_action needs
the env observed, so neither has one signature every policy could take.
Points are in the arm's frame."""

import math
from abc import ABC
from typing import Protocol

import numpy as np

from mahjong_lab.layout import Layout
from mahjong_lab.scripted.feedforward import ServoFeedforward
from mahjong_lab.scripted.kinematics import SEEDS, ArmKinematics
from mahjong_lab.scripted.moves import APPROACH_SPEED, LINE_STEP, Moves
from mahjong_lab.scripted.planning import SPEED_FRACTION
from mahjong_lab.scripted.trajectory import held_direction, min_jerk, steps_for
from mahjong_lab.tasks.common.spec import CONTROL_HZ


class ScriptedPolicy(ABC):
    widen = True
    """Whether free and straight moves widen their poses to float64 before
    they are timed. The tray policy keeps the precision it is given, the
    env's and the IK's float32 where they gave the poses, as its moves were
    first planned; the stand and rack policies widen them."""

    def __init__(self, layout: Layout, num_envs: int, coulomb: bool):
        """num_envs environments' policy. coulomb: whether the engine running
        the scene has the servo's Coulomb friction, as Newton has and PhysX
        has not."""
        self.layout = layout
        self.kinematics = ArmKinematics(layout, batch=SEEDS)
        self.feedforward = ServoFeedforward(self.kinematics, coulomb)
        self.peak_speed = SPEED_FRACTION * layout.arm_servo.max_velocity
        self.steps = np.zeros(num_envs, dtype=int)
        """Each environment's step into what it is moving along."""
        self.direction = np.zeros((num_envs, len(self.kinematics.lower)))
        """Each joint's last direction of motion, -1, 0 or 1, for the
        feedforward's friction."""

    def free(self, start: np.ndarray, goal: np.ndarray, gripper: float) -> Moves:
        """A straight move in joint space, the gripper turning to gripper on
        the same profile."""
        path = np.stack([start, goal])
        if self.widen:
            path = path.astype(float)
        path[1, -1] = gripper
        return Moves(
            *min_jerk(path, steps_for(path, self.peak_speed, CONTROL_HZ), CONTROL_HZ)
        )

    def straight(
        self, path: np.ndarray, gripper: float, speed: float = APPROACH_SPEED
    ) -> Moves:
        """Along path, a straight line, its gripper held at gripper, no
        joint faster than the free moves and speed on average."""
        path = path.astype(float) if self.widen else path.copy()
        path[:, -1] = gripper
        steps = max(
            steps_for(path, self.peak_speed, CONTROL_HZ),
            math.ceil(LINE_STEP * (len(path) - 1) / speed * CONTROL_HZ),
        )
        return Moves(*min_jerk(path, steps, CONTROL_HZ))


class StepPlan(Protocol):
    """A plan a PlannedPolicy steps along."""

    def at(self, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where the arm is to be at the end of step, how fast it moves and
        speeds up, (joints,) each."""
        ...

    def pushed_at(self, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """As at, but where a push takes the arm while one is under way."""
        ...


class PlannedPolicy[P: StepPlan](ScriptedPolicy):
    def __init__(self, layout: Layout, num_envs: int, coulomb: bool, perturb: bool):
        """perturb: whether to push the arm off the plans' hovers and back."""
        super().__init__(layout, num_envs, coulomb)
        self.perturb = perturb
        self.plans: list[P | None] = [None] * num_envs
        self.pushed_direction = np.zeros_like(self.direction)
        """As direction, for the goals pushed sends."""

    def begin(self, env_index: int, plan: P) -> P:
        """Have env_index step along plan from its start; returns plan."""
        self.plans[env_index] = plan
        self.steps[env_index] = 0
        self.direction[env_index] = 0
        self.pushed_direction[env_index] = 0
        return plan

    def select_action(self) -> np.ndarray:
        """Every environment's servo goals for this control step, (envs,
        joints): the demonstration's own, which label the step; after its
        plan, an environment holds where the plan leaves it. pushed gives
        what the servos are sent."""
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
