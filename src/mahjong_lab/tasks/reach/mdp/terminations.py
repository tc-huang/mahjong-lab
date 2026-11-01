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

"""How a reach episode ends, by success.judge."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat

from mahjong_lab.layout import read_layout
from mahjong_lab.tasks.common.mdp.events import episode_term
from mahjong_lab.tasks.common.mdp.state import body_points, on_pad
from mahjong_lab.tasks.common.mdp.terminations import OutcomeTerm
from mahjong_lab.tasks.reach.mdp.events import reach_term
from mahjong_lab.tasks.reach.spec import ReachSpec
from mahjong_lab.tasks.reach.success import Verdict, judge

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GRIPPER = "gripper"
"""The body the fixed jaw's tip is on."""


class reach_outcome(OutcomeTerm):
    """One of judge's outcomes, given as params["outcome"]: "success",
    "pushed" or "wrong_tile". Success needs its dwell to lie wholly at or
    after the episode's judged_from step (mdp.events.lay_out).
    """

    def setup(self, env: ManagerBasedRLEnv) -> None:
        spec = episode_term(env).spec
        assert isinstance(spec, ReachSpec)
        self.spec = spec
        self.layout = read_layout()
        self.robot = SceneEntityCfg("robot", body_names=[GRIPPER])
        self.robot.resolve(env.scene)
        self.tip = torch.tensor(self.layout.fixed_jaw_tip_in_gripper, device=env.device)
        self.held = torch.zeros(
            env.num_envs, self.spec.num_tiles, dtype=torch.long, device=env.device
        )

    def clear(self, ids: torch.Tensor | slice) -> None:
        self.held[ids] = 0

    def judge(self, env: ManagerBasedRLEnv) -> Verdict:
        tip = body_points(env, self.robot, self.tip[None])[:, 0]
        episode = episode_term(env)
        tile_pos, tile_quat = on_pad(env, episode)
        verdict = judge(
            self.spec,
            self.layout.tile_size,
            held_steps=self.held,
            tip=tip,
            tile_pos=tile_pos,
            tile_rot=matrix_from_quat(tile_quat),
            laid_corners=episode.laid_corners,
        )
        self.held = verdict.held_steps
        return verdict

    def __call__(self, env: ManagerBasedRLEnv, outcome: str) -> torch.Tensor:
        value = super().__call__(env, outcome)
        if outcome == "success":
            dwell = self.owner.spec.dwell_steps
            judged = env.episode_length_buf >= reach_term(env).judged_from + dwell
            return value & judged
        return value
