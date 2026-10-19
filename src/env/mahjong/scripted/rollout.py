"""Driving a reach env with its scripted policy: every environment runs
episode after episode, each planned as it starts, until the caller stops
iterating. Each step adds the goals the policy intended to the env's
recorded episodes as intended_actions, apart from the actions it took."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from env.mahjong.layout import Layout
from env.mahjong.scripted.bridge import actions, replan
from env.mahjong.scripted.reach_policy import ReachPolicy

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


@dataclass(frozen=True)
class Step:
    """One control step of every environment."""

    planned: list[int]
    """The environments whose episode this step began, planned just before
    it."""
    ended: list[int]
    """The environments whose episode this step ended; the env has reset
    them, and their next episodes are planned before the next step."""
    planning_s: float
    """Wall time spent planning before this step [s]."""
    goals: np.ndarray | None = None
    """The servo goals sent this step, (envs, joints), where the rollout
    passes them on."""


def rollout(
    env: ManagerBasedRLEnv, layout: Layout, policy: ReachPolicy
) -> Iterator[Step]:
    """Reset env, then step it with policy for as long as the caller
    iterates. Each step is yielded before the episodes it ended are
    replanned, so the policy's plans are still those the step acted on."""
    env.reset()
    planned = list(range(env.num_envs))
    while True:
        start = time.perf_counter()
        replan(env, layout, policy, planned)
        planning_s = time.perf_counter() - start
        intended, taken = actions(env, policy)
        env.recorder_manager.add_to_episodes("intended_actions", intended)
        _, _, terminated, truncated, _ = env.step(taken)
        ended = (terminated | truncated).cpu().nonzero().flatten().tolist()
        yield Step(planned, ended, planning_s)
        planned = ended
