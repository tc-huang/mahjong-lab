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


def rack_plan_fields(draws: dict[int, RackDraws]) -> dict[str, torch.Tensor]:
    """What to record of draws, by environment, how the rack policy's pick
    of the standing tile goes in Rack episodes that have just started, as
    RackExpert.reset returns them, each field one row per draw, in draws'
    order, as stand_plan_fields names a pick's: how far off the hover the
    approach goes, zeros for none, the fixed jaw's gap, hover and speed
    drawn, and how far short of the stop the place sets the tile down. A
    StandRack episode plans its rack pick only once the tile stands,
    mid-episode, so it records the stand's first pick instead
    (stand_plan_fields). draws must not be empty."""
    rows = np.array(
        [
            [
                *(np.zeros(4) if d.pick_detour is None else d.pick_detour),
                d.fixed_jaw_gap,
                d.hover,
                d.approach_speed,
                d.slide_in,
            ]
            for d in draws.values()
        ]
    )
    plan = torch.tensor(rows, dtype=torch.float32)
    return {
        "pick_detour": plan[:, :4],
        "fixed_jaw_gap": plan[:, 4:5],
        "hover": plan[:, 5:6],
        "approach_speed": plan[:, 6:7],
        "slide_in": plan[:, 7:],
    }


class RackingExpert[P, R: RackingPolicy](SegmentedExpert[P, State]):
    """What the rack tasks' experts share: their policy, a policy_type, an
    R, made from env's rack spec, and env read as the stand expert reads
    it. env's config has to start its tiles as the policy's tasks do
    (RackingPolicy.start_standing)."""

    policy: R

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        layout: Layout,
        policy_type: type[R],
        detour: bool = False,
        vary: bool = False,
        start_still_steps: int = 0,
    ) -> None:
        if env.cfg.start_standing != policy_type.start_standing:
            raise ValueError(
                f"{policy_type.__name__} drives the tasks whose start_standing is "
                f"{policy_type.start_standing}, not {env.cfg.start_standing}"
            )
        super().__init__(env, layout)
        spec = rack_spec(env.cfg.num_tiles, env.cfg.faces, env.cfg.start_standing)
        self.policy = policy_type(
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


class RackExpert(RackingExpert[RackDraws, RackPolicy]):
    """The Rack tasks' scripted policy bound to env."""

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        layout: Layout,
        detour: bool = False,
        vary: bool = False,
        start_still_steps: int = 0,
    ) -> None:
        super().__init__(env, layout, RackPolicy, detour, vary, start_still_steps)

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


class StandRackExpert(RackingExpert[Pick | None, StandRackPolicy]):
    """The StandRack tasks' scripted policy bound to env."""

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        layout: Layout,
        detour: bool = False,
        vary: bool = False,
        start_still_steps: int = 0,
    ) -> None:
        super().__init__(env, layout, StandRackPolicy, detour, vary, start_still_steps)

    def reset(self, env_ids: list[int]) -> dict[int, Pick | None]:
        """Plan the episodes the environments env_ids have just begun;
        returns their first picks off the pad, as stand_bridge.plan does:
        the rack's pick comes only once the tile stands, mid-episode."""
        return stand_bridge.plan(self.env, self.layout, self.policy, env_ids)

    def plan_fields(self, plans: dict[int, Pick | None]) -> dict[str, torch.Tensor]:
        """What the recorded episodes take of plans, as reset returns them,
        field by field (stand_bridge.stand_plan_fields)."""
        return stand_plan_fields(plans)


def rack_expert(
    env: ManagerBasedRLEnv,
    layout: Layout,
    detour: bool = False,
    vary: bool = False,
    start_still_steps: int = 0,
) -> RackExpert | StandRackExpert:
    """The expert for env's rack task: RackExpert where its config starts
    the tile standing, StandRackExpert where it starts it on the pad."""
    expert = RackExpert if env.cfg.start_standing else StandRackExpert
    return expert(env, layout, detour, vary, start_still_steps)
