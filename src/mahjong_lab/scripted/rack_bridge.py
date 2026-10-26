"""Between the rack envs and their scripted policy: the stand policy's
bridge, whose state and plan the rack policy shares, and RackExpert, the
policy made for a rack task bound to an env."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from mahjong_lab.layout import Layout
from mahjong_lab.scripted import stand_bridge
from mahjong_lab.scripted.bridge import coulomb
from mahjong_lab.scripted.expert import SegmentedExpert
from mahjong_lab.scripted.rack_policy import RackDraws, RackPolicy
from mahjong_lab.scripted.stand_bridge import stand_plan_fields, state
from mahjong_lab.scripted.stand_policy import Pick, State
from mahjong_lab.tasks.rack.spec import rack_spec

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["RackExpert", "plan", "state"]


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


def rack_plan_fields(draws: dict[int, RackDraws]) -> dict[str, torch.Tensor]:
    """What to record of draws, by environment, how the rack policy's pick
    of the standing tile goes in Rack episodes that have just started, as
    RackExpert.reset returns them, each field one row per draw, in draws'
    order, as stand_plan_fields names a pick's: how far off the hover the
    approach goes, zeros for none, and the fixed jaw's gap, hover and speed
    drawn. A StandRack episode plans its rack pick only once the tile
    stands, mid-episode, so it records the stand's first pick instead
    (stand_plan_fields). draws must not be empty."""
    rows = np.array(
        [
            [
                *(np.zeros(4) if d.pick_detour is None else d.pick_detour),
                d.fixed_jaw_gap,
                d.hover,
                d.approach_speed,
            ]
            for d in draws.values()
        ]
    )
    plan = torch.tensor(rows, dtype=torch.float32)
    return {
        "pick_detour": plan[:, :4],
        "fixed_jaw_gap": plan[:, 4:5],
        "hover": plan[:, 5:6],
        "approach_speed": plan[:, 6:],
    }


class RackExpert(SegmentedExpert[Any, State]):
    """A rack task's scripted policy bound to env. standing: whether env's
    tile starts standing at the stand spot, as the Rack tasks lay it out,
    rather than face up on the pad. Its plans are the rack's draws or the
    stand's first picks as standing has it, so they are typed Any."""

    policy: RackPolicy

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        layout: Layout,
        standing: bool,
        detour: bool = False,
        vary: bool = False,
        start_still_steps: int = 0,
    ) -> None:
        super().__init__(env, layout)
        spec = rack_spec(env.cfg.num_tiles, env.cfg.faces, standing)
        self.policy = RackPolicy(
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

    def reset(
        self, env_ids: list[int]
    ) -> dict[int, Pick | None] | dict[int, RackDraws]:
        """Plan the episodes the environments env_ids have just begun;
        returns what plan does."""
        return plan(self.env, self.layout, self.policy, env_ids)

    def observe(self, env_index: int) -> State:
        """env_index's joint positions and target, as stand_bridge.state
        reads them."""
        return state(self.env, self.layout, env_index)

    def plan_fields(
        self, plans: dict[int, Pick | None] | dict[int, RackDraws]
    ) -> dict[str, torch.Tensor]:
        """What the recorded episodes take of plans, as reset returns them,
        field by field: rack_plan_fields in a Rack task,
        stand_bridge.stand_plan_fields in a StandRack task."""
        if self.policy.standing:
            return rack_plan_fields(cast(dict[int, RackDraws], plans))
        return stand_plan_fields(cast(dict[int, Pick | None], plans))
