"""Between the stand env and its scripted policy: what the policy reads of
each episode, which is the env's own state, as each segment is planned.
Steps the env episode after episode, as the tray policy's rollout does."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat

from env.mahjong.layout import Layout
from env.mahjong.scripted.bridge import coulomb, joint_positions
from env.mahjong.scripted.reach_policy import policy_rng
from env.mahjong.scripted.rollout import Step
from env.mahjong.scripted.stand_policy import StandPolicy, State
from env.mahjong.tasks.reach.mdp import episode_term
from env.mahjong.tasks.stand.spec import stand_spec

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def make_policy(
    env: ManagerBasedRLEnv,
    layout: Layout,
    detour: bool = False,
    vary: bool = False,
    start_still_steps: int = 0,
) -> StandPolicy:
    spec = stand_spec(env.cfg.num_tiles, env.cfg.faces)
    return StandPolicy(
        layout,
        spec.spot_from_pan_m,
        env.num_envs,
        coulomb(env),
        detour,
        vary,
        start_still_steps,
        either_end_up=spec.either_end_up,
    )


def state(env: ManagerBasedRLEnv, layout: Layout, env_index: int) -> State:
    """env_index's joint positions and target, in the arm's frame."""
    body = int(episode_term(env).on_pad[env_index, 0])
    data = env.scene["tiles"].data
    pos = data.body_link_pos_w.torch[env_index, body] - env.scene.env_origins[env_index]
    rot = matrix_from_quat(data.body_link_quat_w.torch[env_index, body][None])[0]
    arm = np.array(layout.arm.pos)
    return State(
        q=joint_positions(env, [env_index])[0],
        tile_pos=pos.cpu().numpy() - arm,
        tile_rot=rot.cpu().numpy(),
    )


def start(
    env: ManagerBasedRLEnv, layout: Layout, policy: StandPolicy, env_ids: list[int]
) -> None:
    """Plan the first segments of the episodes env_ids have just started."""
    episode = episode_term(env)
    for env_id in env_ids:
        rng = policy_rng(episode.seed, env_id, int(episode.episodes[env_id]) - 1)
        policy.start(env_id, rng, state(env, layout, env_id))


def rollout(
    env: ManagerBasedRLEnv, layout: Layout, policy: StandPolicy
) -> Iterator[Step]:
    """Reset env, then step it with policy for as long as the caller
    iterates; each step is yielded before the episodes it ended are
    started again."""
    env.reset()
    planned = list(range(env.num_envs))
    while True:
        begin = time.perf_counter()
        start(env, layout, policy, planned)
        goals = policy.act(lambda e: state(env, layout, e))
        planning_s = time.perf_counter() - begin
        goals_t = torch.tensor(goals, dtype=torch.float32, device=env.device)
        env.recorder_manager.add_to_episodes("intended_actions", goals_t)
        _, _, terminated, truncated, _ = env.step(goals_t)
        ended = (terminated | truncated).cpu().nonzero().flatten().tolist()
        yield Step(planned, ended, planning_s, goals)
        planned = ended
