"""Between the rack envs and their scripted policies: the stand policy's
bridge, whose state and plan the rack policies share, and RackExpert and
StandRackExpert, the Rack and StandRack tasks' policies bound to an env."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from mahjong_lab.layout import Layout
from mahjong_lab.scripted import stand_bridge
from mahjong_lab.scripted.bridge import coulomb
from mahjong_lab.scripted.expert import SegmentedExpert
from mahjong_lab.scripted.rack_policy import (
    RackDraws,
    RackingPolicy,
    RackPolicy,
    StandRackPolicy,
)
from mahjong_lab.scripted.stand_bridge import stand_plan_fields, state
from mahjong_lab.scripted.stand_policy import Pick, State
from mahjong_lab.tasks.rack.spec import rack_spec

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["RackExpert", "StandRackExpert", "state"]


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


class RackingExpert[P](SegmentedExpert[P, State]):
    """What the rack tasks' experts share: their policy, of policy_type,
    made from env's rack spec, and env read as the stand expert reads it.
    start_standing: whether the expert's tasks start with the tile standing
    at the stand spot, as env's config must say too."""

    policy: RackingPolicy
    policy_type: type[RackingPolicy]
    start_standing: bool

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        layout: Layout,
        detour: bool = False,
        vary: bool = False,
        start_still_steps: int = 0,
    ) -> None:
        if env.cfg.start_standing != self.start_standing:
            raise ValueError(
                f"{type(self).__name__} drives the tasks whose start_standing is "
                f"{self.start_standing}, not {env.cfg.start_standing}"
            )
        super().__init__(env, layout)
        spec = rack_spec(env.cfg.num_tiles, env.cfg.faces, env.cfg.start_standing)
        self.policy = self.policy_type(
            layout,
            spec.spot_from_pan_m,
            env.num_envs,
            coulomb(env),
            detour=detour,
            vary=vary,
            start_still_steps=start_still_steps,
            either_end_up=spec.either_end_up,
        )

    def observe(self, env_index: int) -> State:
        """env_index's joint positions and target, as stand_bridge.state
        reads them."""
        return state(self.env, self.layout, env_index)


class RackExpert(RackingExpert[RackDraws]):
    """The Rack tasks' scripted policy bound to env."""

    policy: RackPolicy
    policy_type = RackPolicy
    start_standing = True

    def reset(self, env_ids: list[int]) -> dict[int, RackDraws]:
        """Plan the episodes the environments env_ids have just begun, as
        stand_bridge.plan does; returns what each one's rack pick drew, as
        its episode starts at it."""
        stand_bridge.plan(self.env, self.layout, self.policy, env_ids)
        return {env_id: self.policy.draws[env_id] for env_id in env_ids}

    def plan_fields(self, plans: dict[int, RackDraws]) -> dict[str, torch.Tensor]:
        """What the recorded episodes take of plans, as reset returns them,
        field by field (rack_plan_fields)."""
        return rack_plan_fields(plans)


class StandRackExpert(RackingExpert[Pick | None]):
    """The StandRack tasks' scripted policy bound to env."""

    policy: StandRackPolicy
    policy_type = StandRackPolicy
    start_standing = False

    def reset(self, env_ids: list[int]) -> dict[int, Pick | None]:
        """Plan the episodes the environments env_ids have just begun;
        returns their first picks off the pad, as stand_bridge.plan does:
        the rack's pick comes only once the tile stands, mid-episode."""
        return stand_bridge.plan(self.env, self.layout, self.policy, env_ids)

    def plan_fields(self, plans: dict[int, Pick | None]) -> dict[str, torch.Tensor]:
        """What the recorded episodes take of plans, as reset returns them,
        field by field (stand_bridge.stand_plan_fields)."""
        return stand_plan_fields(plans)
