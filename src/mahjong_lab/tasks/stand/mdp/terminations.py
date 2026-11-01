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

"""How a stand episode ends, by success.judge."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat

from mahjong_lab.layout import read_grasp, read_layout, read_stand
from mahjong_lab.tasks.common.mdp.events import episode_term
from mahjong_lab.tasks.common.mdp.state import body_points, laid_target, on_pad
from mahjong_lab.tasks.common.mdp.terminations import OutcomeTerm
from mahjong_lab.tasks.stand.spec import StandSpec
from mahjong_lab.tasks.stand.success import Spot, Verdict, judge

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GRIPPER = "gripper"
"""The body the grasps' held centers are on."""


class stand_outcome(OutcomeTerm):
    """One of judge's outcomes, given as params["outcome"]: "success",
    "pushed" or "dropped"."""

    def setup(self, env: ManagerBasedRLEnv) -> None:
        spec = episode_term(env).spec
        assert isinstance(spec, StandSpec)
        self.spec = spec
        self.layout = read_layout()
        stand = read_stand()
        pan = np.array(self.layout.pan_axis_xy)
        spot = pan + np.array(self.spec.spot_from_pan_m)
        assert np.allclose(spot, stand.spot_xy, atol=1e-6), (
            "stand.json was measured at another spot; rerun scripts/check_stand_tile.py"
        )
        self.spot = Spot(
            xy=(float(spot[0]), float(spot[1])),
            pan_xy=self.layout.pan_axis_xy,
            floor_z=self.layout.table_top_z,
            room=stand.keep_out,
        )
        self.robot = SceneEntityCfg("robot", body_names=[GRIPPER])
        self.robot.resolve(env.scene)
        # The stand grasp's and, for a tile it cannot take, the tray's.
        self.held = torch.tensor(
            [stand.held_center_in_gripper, read_grasp().grasp_point_in_gripper],
            device=env.device,
        )
        n = env.num_envs
        self.standing = torch.zeros(n, dtype=torch.long, device=env.device)
        self.loose = torch.zeros(n, dtype=torch.long, device=env.device)
        self.lifted = torch.zeros(n, dtype=torch.bool, device=env.device)

    def clear(self, ids: torch.Tensor | slice) -> None:
        self.standing[ids] = 0
        self.loose[ids] = 0
        self.lifted[ids] = False

    def judge(self, env: ManagerBasedRLEnv) -> Verdict:
        origins = env.scene.env_origins
        held_center = body_points(env, self.robot, self.held) - origins[:, None]
        episode = episode_term(env)
        tile_pos, tile_quat = on_pad(env, episode)
        laid_pos = laid_target(episode, self.layout.tile_size)
        verdict = judge(
            self.spec,
            self.layout.tile_size,
            self.spot,
            standing_steps=self.standing,
            loose_steps=self.loose,
            lifted=self.lifted,
            held_center=held_center,
            tile_pos=tile_pos - origins[:, None],
            tile_rot=matrix_from_quat(tile_quat),
            laid_pos=laid_pos - origins,
            laid_corners=episode.laid_corners - origins[:, None, None],
        )
        self.standing, self.loose, self.lifted = (
            verdict.standing_steps,
            verdict.loose_steps,
            verdict.lifted,
        )
        return verdict
