"""Between the rack envs and their scripted policy: the stand policy's
bridge, whose state and plan the rack policy shares, with the policy
made for a rack task, and RackExpert, the policy bound to an env."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mahjong_lab.layout import Layout
from mahjong_lab.recording import rack_plan_fields, stand_plan_fields
from mahjong_lab.scripted import stand_bridge
from mahjong_lab.scripted.bridge import coulomb, env_action
from mahjong_lab.scripted.rack_policy import RackDraws, RackPolicy
from mahjong_lab.scripted.stand_bridge import state
from mahjong_lab.scripted.stand_policy import Pick
from mahjong_lab.tasks.rack.spec import rack_spec

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["RackExpert", "make_policy", "plan", "state"]


def make_policy(
    env: ManagerBasedRLEnv,
    layout: Layout,
    standing: bool,
    detour: bool = False,
    vary: bool = False,
    start_still_steps: int = 0,
) -> RackPolicy:
    """standing: whether env's tile starts standing at the stand spot, as
    the Rack tasks lay it out, rather than face up on the pad."""
    spec = rack_spec(env.cfg.num_tiles, env.cfg.faces, standing)
    return RackPolicy(
        layout,
        spec.spot_from_pan_m,
        env.num_envs,
        coulomb(env),
        standing,
        detour=detour,
        vary=vary,
        start_still_steps=start_still_steps,
        either_end_up=spec.either_end_up,
    )


def plan(
    env: ManagerBasedRLEnv, layout: Layout, policy: RackPolicy, env_ids: list[int]
) -> dict[int, Pick | None] | dict[int, RackDraws]:
    """Plan the episodes env_ids have just begun, as stand_bridge.plan does;
    returns, by environment, the stand's first picks off the pad in a
    StandRack task, or what the rack's pick drew in a Rack task, whose
    episodes start at it."""
    picks = stand_bridge.plan(env, layout, policy, env_ids)
    if policy.standing:
        return {env_id: policy.draws[env_id] for env_id in env_ids}
    return picks


class RackExpert:
    """A rack task's scripted policy bound to env: what reads env for it
    and gives its goals to env, as StandExpert does the stand policy's."""

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        layout: Layout,
        standing: bool,
        detour: bool = False,
        vary: bool = False,
        start_still_steps: int = 0,
    ) -> None:
        self.env = env
        self.layout = layout
        self.policy = make_policy(
            env, layout, standing, detour, vary, start_still_steps
        )

    def reset(
        self, env_ids: list[int]
    ) -> dict[int, Pick | None] | dict[int, RackDraws]:
        """Plan the episodes the environments env_ids have just begun;
        returns what plan does."""
        return plan(self.env, self.layout, self.policy, env_ids)

    def select_action(self) -> torch.Tensor:
        """The policy's goals for this control step as env's action, as
        StandExpert.select_action gives them."""
        return env_action(
            self.env,
            self.policy.select_action(lambda e: state(self.env, self.layout, e)),
        )

    def pushed(self, intended_action: torch.Tensor) -> torch.Tensor:
        """intended_action: the rack policy pushes nothing."""
        return intended_action

    def plan_fields(
        self, plans: dict[int, Pick | None] | dict[int, RackDraws]
    ) -> dict[str, torch.Tensor]:
        """What the recorded episodes take of plans, as reset returns them,
        field by field: recording.rack_plan_fields in a Rack task,
        recording.stand_plan_fields in a StandRack task."""
        if self.policy.standing:
            return rack_plan_fields(cast(dict[int, RackDraws], plans))
        return stand_plan_fields(cast(dict[int, Pick | None], plans))
