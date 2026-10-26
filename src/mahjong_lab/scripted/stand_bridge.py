"""Between the stand env and its scripted policy: what the policy reads of
each episode, which is the env's own state, as each segment is planned."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from isaaclab.utils.math import matrix_from_quat

from mahjong_lab.layout import Layout
from mahjong_lab.scripted.bridge import coulomb, joint_positions
from mahjong_lab.scripted.reach_policy import policy_rng
from mahjong_lab.scripted.stand_policy import StandPolicy, State
from mahjong_lab.tasks.common.mdp.events import episode_term
from mahjong_lab.tasks.stand.spec import stand_spec

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def make_policy(env: ManagerBasedRLEnv, layout: Layout) -> StandPolicy:
    spec = stand_spec(env.cfg.num_tiles, env.cfg.faces)
    return StandPolicy(layout, spec.spot_from_pan_m, env.num_envs, coulomb(env))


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


def plan(
    env: ManagerBasedRLEnv, layout: Layout, policy: StandPolicy, env_ids: list[int]
) -> None:
    """Plan the first segments of the episodes env_ids have just begun; the
    policy plans each later one from state as the one before ends."""
    episode = episode_term(env)
    for env_id in env_ids:
        rng = policy_rng(episode.seed, env_id, int(episode.episodes[env_id]) - 1)
        policy.start(env_id, rng, state(env, layout, env_id))
