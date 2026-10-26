"""Experts: the tasks' scripted policies bound to an env, which read the env
for their policy and give its goals to the env, alike for every task, so
that record.py and the runs drive any task the same way: reset plans the
episodes that have just begun and returns their plans, select_action gives
the step's goals, the demonstration's own, which label it, pushed what the
servos are sent, and plan_fields what the recorded episodes take of the
plans reset returned.

Two kinds, as the policies plan: a PlannedExpert's policy plans a
timetable as each episode begins and may push the arm off it (the reach
and tray policies); a SegmentedExpert's plans an episode a segment at a
time, observing the env as each ends (the stand and rack policies). Each
task's expert is in its bridge."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch

from mahjong_lab.layout import Layout
from mahjong_lab.scripted.bridge import env_action

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class Expert[P](ABC):
    """A task's scripted policy bound to env: what reads env for it and
    gives its goals to env. P is what reset returns per environment, and
    plan_fields takes."""

    def __init__(self, env: ManagerBasedRLEnv, layout: Layout) -> None:
        self.env = env
        self.layout = layout

    @abstractmethod
    def reset(self, env_ids: list[int]) -> dict[int, P]:
        """Plan the episodes the environments env_ids have just begun;
        returns their plans, by environment."""

    @abstractmethod
    def select_action(self) -> torch.Tensor:
        """The policy's goals for this control step, the demonstration's
        own, which label the step, as env's action."""

    def pushed(self, intended_action: torch.Tensor) -> torch.Tensor:
        """What env is to take for the step select_action has just given
        intended_action for: intended_action, as nothing is pushed."""
        return intended_action

    @abstractmethod
    def plan_fields(self, plans: dict[int, P]) -> dict[str, torch.Tensor]:
        """What the recorded episodes take of plans, as reset returns them,
        field by field, one row per plan in plans' order; plans must not
        be empty."""


class PlanningPolicy(Protocol):
    """What a PlannedExpert asks of its policy."""

    perturb: bool

    def select_action(self) -> np.ndarray: ...

    def pushed(self) -> np.ndarray: ...


class PlannedExpert[P](Expert[P]):
    """An expert whose policy plans each episode as a timetable as it
    begins, and, made to perturb, pushes the arm off its hovers."""

    policy: PlanningPolicy

    def select_action(self) -> torch.Tensor:
        """The policy's goals for this control step, the demonstration's
        own, which label the step, as env's action."""
        return env_action(self.env, self.policy.select_action())

    def pushed(self, intended_action: torch.Tensor) -> torch.Tensor:
        """What env is to take for the step select_action has just given
        intended_action for: intended_action, or, when the policy perturbs,
        the goals its pushes send (its pushed)."""
        if not self.policy.perturb:
            return intended_action
        return env_action(self.env, self.policy.pushed())


class SegmentingPolicy[O](Protocol):
    """What a SegmentedExpert asks of its policy."""

    def select_action(self, observe: Callable[[int], O]) -> np.ndarray: ...


class SegmentedExpert[P, O](Expert[P]):
    """An expert whose policy plans each episode a segment at a time, each
    from what observe gives, O, as the one before ends; it pushes
    nothing."""

    policy: SegmentingPolicy[O]

    @abstractmethod
    def observe(self, env_index: int) -> O:
        """What env_index's next segment is planned from, read off env."""

    def select_action(self) -> torch.Tensor:
        """The policy's goals for this control step as env's action, each
        environment's next segment planned from observe as the one before
        ends."""
        return env_action(self.env, self.policy.select_action(self.observe))
