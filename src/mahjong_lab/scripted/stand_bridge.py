"""Between the stand env and its scripted policy: what the policy reads of
each episode, which is the env's own state, as each segment is planned, and
StandExpert, the policy bound to an env, which plans each episode as it
starts and gives the policy's goals as the env's actions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat

from mahjong_lab.layout import Layout
from mahjong_lab.recording import stand_plan_fields
from mahjong_lab.scripted.bridge import coulomb, env_action, joint_positions
from mahjong_lab.scripted.reach_policy import policy_rng
from mahjong_lab.scripted.stand_policy import Pick, StandPolicy, State
from mahjong_lab.tasks.common.mdp.events import episode_term
from mahjong_lab.tasks.stand.spec import stand_spec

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


def plan(
    env: ManagerBasedRLEnv, layout: Layout, policy: StandPolicy, env_ids: list[int]
) -> dict[int, Pick | None]:
    """Plan the first segments of the episodes env_ids have just begun; the
    policy plans each later one from state as the one before ends. Returns
    each episode's first pick off the pad, by environment, None where none
    was planned."""
    episode = episode_term(env)
    for env_id in env_ids:
        rng = policy_rng(episode.seed, env_id, int(episode.episodes[env_id]) - 1)
        policy.start(env_id, rng, state(env, layout, env_id))
    return {env_id: policy.picks[env_id] for env_id in env_ids}


class StandExpert:
    """The stand task's scripted policy bound to env: what reads env for it
    and gives its goals to env."""

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        layout: Layout,
        detour: bool = False,
        vary: bool = False,
        start_still_steps: int = 0,
    ) -> None:
        self.env = env
        self.layout = layout
        self.policy = make_policy(env, layout, detour, vary, start_still_steps)

    def reset(self, env_ids: list[int]) -> dict[int, Pick | None]:
        """Plan the episodes the environments env_ids have just begun;
        returns their first picks off the pad, as plan does."""
        return plan(self.env, self.layout, self.policy, env_ids)

    def select_action(self) -> torch.Tensor:
        """The policy's goals for this control step as env's action, each
        environment's next segment planned from env's state as the one
        before ends."""
        return env_action(
            self.env,
            self.policy.select_action(lambda e: state(self.env, self.layout, e)),
        )

    def pushed(self, intended_action: torch.Tensor) -> torch.Tensor:
        """intended_action: the stand policy pushes nothing."""
        return intended_action

    def plan_fields(self, picks: dict[int, Pick | None]) -> dict[str, torch.Tensor]:
        """What the recorded episodes take of picks, as reset returns them,
        field by field (recording.stand_plan_fields)."""
        return stand_plan_fields(picks)
