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

"""The reach task's reset: common.mdp's, laying the tiles out with no room
kept around them and naming the target in the reach task's words."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mahjong_lab.layout import read_reach
from mahjong_lab.tasks.common.mdp import events as common
from mahjong_lab.tasks.common.sampling import Sampler
from mahjong_lab.tasks.reach.instruction import instruction
from mahjong_lab.tasks.reach.sampling import sampler
from mahjong_lab.tasks.reach.spec import ReachSpec, reach_spec

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg


class lay_out(common.lay_out):
    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.judged_from = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
        """The step from which each episode's success is judged, its dwell
        over the target counting only from then: the scripted reach
        policy's pushes end there (scripted.reach_bridge.ReachExpert.reset).
        Zero, judging from the start, until whoever runs the episode sets
        it; the reach terminations read it."""

    def __call__(self, env: ManagerBasedRLEnv, env_ids: torch.Tensor | slice | None):
        super().__call__(env, env_ids)
        self.judged_from[common.env_indices(env, env_ids).to(env.device)] = 0

    def make_spec(self, env: ManagerBasedRLEnv) -> ReachSpec:
        return reach_spec(env.cfg.num_tiles, env.cfg.faces)

    def make_sampler(self) -> Sampler:
        assert isinstance(self.spec, ReachSpec)
        return sampler(self.spec, self.layout, read_reach())

    def instruction(self, face_id: str) -> str:
        return instruction(face_id)


def reach_term(env: ManagerBasedRLEnv) -> lay_out:
    """The reach task's lay_out term of env's reset events."""
    term = common.episode_term(env)
    assert isinstance(term, lay_out)
    return term
