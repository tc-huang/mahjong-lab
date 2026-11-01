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

"""The scripted policies' base classes. ScriptedPolicy is what every
scripted policy of the arm holds and moves with: its kinematics and servo
feedforward, the free moves' peak speed, each environment's step and
direction of motion, and the free and straight moves. PlannedPolicy is a
ScriptedPolicy that plans each episode as a timetable as it begins, a
StepPlan, and acts by stepping along it; made to perturb, it pushes the arm
off the plan's hovers (scripted.perturbation). SegmentedPolicy is a
ScriptedPolicy that plans an episode a segment at a time, each from the
env's state as the one before ends, as its episode, which each such policy
writes, yields them. The reach and tray policies are PlannedPolicies; the
stand and rack policies are SegmentedPolicies.

Only SegmentedPolicy is abstract, in its episode, which every segmented
policy writes alike. ScriptedPolicy and PlannedPolicy name no reset or
select_action to write: what an episode is planned from differs by task,
and a SegmentedPolicy's select_action needs the env observed, so no one
signature fits every policy. Points are in the arm's frame."""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from typing import Protocol

import numpy as np

from mahjong_lab.assets import SO101_JOINTS, SO101_REST_DEG
from mahjong_lab.layout import Layout
from mahjong_lab.scripted.feedforward import ServoFeedforward
from mahjong_lab.scripted.kinematics import SEEDS, ArmKinematics
from mahjong_lab.scripted.moves import APPROACH_SPEED, Moves
from mahjong_lab.scripted.planning import LINE_STEP, SPEED_FRACTION
from mahjong_lab.scripted.trajectory import held_direction, min_jerk, steps_for
from mahjong_lab.tasks.common.spec import CONTROL_HZ

REST = np.radians([SO101_REST_DEG[j] for j in SO101_JOINTS])
"""The arm's rest pose, in SO101_JOINTS' order."""


class ScriptedPolicy:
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


class SegmentState(Protocol):
    """What a SegmentedPolicy's segment is planned from."""

    @property
    def q(self) -> np.ndarray:
        """(joints,): the arm's joint positions, in SO101_JOINTS' order."""
        ...


class SegmentedPolicy[S: SegmentState](ScriptedPolicy, ABC):
    def __init__(self, layout: Layout, num_envs: int, coulomb: bool):
        super().__init__(layout, num_envs, coulomb)
        self.episodes: list[Generator[Moves, S, None] | None] = [None] * num_envs
        self.moves: list[Moves | None] = [None] * num_envs
        self.failures: list[str | None] = [None] * num_envs
        """Why each environment's episode stopped short, None while it has
        not."""
        self.goal = np.tile(REST, (num_envs, 1))
        """Each environment's last goal, held when it has no move."""

    @abstractmethod
    def episode(
        self, env_index: int, rng: np.random.Generator, state: S
    ) -> Generator[Moves, S, None]:
        """env_index's episode's segments, each yielded as the one before
        ends and sent the state it is planned from, the first from state;
        a failure is set in self.failures[env_index] before returning."""

    def start(self, env_index: int, rng: np.random.Generator, state: S) -> None:
        """Plan env_index's episode's first segment from state."""
        self.failures[env_index] = None
        self.goal[env_index] = state.q
        self.steps[env_index] = 0
        episode = self.episodes[env_index] = self.episode(env_index, rng, state)
        self.moves[env_index] = next(episode, None)

    def stop(self, env_index: int, why: str) -> None:
        """Have env_index's episode stopped short, for why; episode then
        returns."""
        self.failures[env_index] = why

    def phase(self, env_index: int) -> str:
        """The name of the part of the segment env_index is in."""
        moves = self.moves[env_index]
        if moves is None:
            return "done" if self.failures[env_index] is None else "stopped"
        step = int(self.steps[env_index])
        return next((name for name, end in moves.phases if step < end), "-")

    def select_action(self, observe: Callable[[int], S]) -> np.ndarray:
        """Every environment's servo goals for this control step, (envs,
        joints); a segment that has ended has the next planned from
        observe(env_index) first."""
        n, joints = self.direction.shape
        planned = np.zeros((3, n, joints))
        for e in range(n):
            moves = self.moves[e]
            if moves is not None and self.steps[e] >= len(moves.q):
                episode = self.episodes[e]
                moves = self.moves[e] = None
                if episode is not None:
                    try:
                        moves = self.moves[e] = episode.send(observe(e))
                    except StopIteration:
                        self.episodes[e] = None
                self.steps[e] = 0
            if moves is None:
                planned[0, e] = self.goal[e]
                continue
            i = int(self.steps[e])
            planned[:, e] = moves.q[i], moves.qd[i], moves.qdd[i]
            self.goal[e] = moves.q[i]
            self.steps[e] += 1
        self.direction = held_direction(planned[1], self.direction)
        q, qd, qdd = planned
        return self.feedforward(q, qd, qdd, direction=self.direction)
