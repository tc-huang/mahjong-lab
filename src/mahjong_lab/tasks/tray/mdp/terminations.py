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

"""How a tray episode ends, by success.judge."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat

from mahjong_lab.layout import read_grasp, read_layout
from mahjong_lab.tasks.common.mdp.events import episode_term
from mahjong_lab.tasks.common.mdp.state import body_points, laid_target, on_pad
from mahjong_lab.tasks.common.mdp.terminations import OutcomeTerm
from mahjong_lab.tasks.tray.pose import moving_tray_poses
from mahjong_lab.tasks.tray.spec import TraySpec
from mahjong_lab.tasks.tray.success import Verdict, judge

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GRIPPER = "gripper"
"""The body the grasp point is on."""


class tray_outcome(OutcomeTerm):
    """One of judge's outcomes, given as params["outcome"]: "success",
    "pushed" or "dropped"."""

    def setup(self, env: ManagerBasedRLEnv) -> None:
        spec = episode_term(env).spec
        assert isinstance(spec, TraySpec)
        self.spec = spec
        self.layout = read_layout()
        self.robot = SceneEntityCfg("robot", body_names=[GRIPPER])
        self.robot.resolve(env.scene)
        self.jaw = SceneEntityCfg("robot", joint_names=[GRIPPER])
        self.jaw.resolve(env.scene)
        self.grasp = torch.tensor(
            read_grasp().grasp_point_in_gripper, device=env.device
        )
        n = env.num_envs
        self.seated = torch.zeros(n, dtype=torch.long, device=env.device)
        self.loose = torch.zeros(n, dtype=torch.long, device=env.device)
        self.lifted = torch.zeros(n, dtype=torch.bool, device=env.device)

    def clear(self, ids: torch.Tensor | slice) -> None:
        self.seated[ids] = 0
        self.loose[ids] = 0
        self.lifted[ids] = False

    def judge(self, env: ManagerBasedRLEnv) -> Verdict:
        robot = env.scene["robot"]
        origins = env.scene.env_origins
        grasp_point = body_points(env, self.robot, self.grasp[None])[:, 0] - origins
        episode = episode_term(env)
        tile_pos, tile_quat = on_pad(env, episode)
        laid_pos = laid_target(episode, self.layout.tile_size)
        tray_pos, tray_rot = moving_tray_poses(env)
        verdict = judge(
            self.spec,
            self.layout.tile_size,
            self.layout.tray,
            seated_steps=self.seated,
            loose_steps=self.loose,
            lifted=self.lifted,
            grasp_point=grasp_point,
            gripper=robot.data.joint_pos.torch[:, self.jaw.joint_ids[0]],
            tile_pos=tile_pos - origins[:, None],
            tile_rot=matrix_from_quat(tile_quat),
            laid_pos=laid_pos - origins,
            laid_corners=episode.laid_corners - origins[:, None, None],
            tray_pos=tray_pos,
            tray_rot=tray_rot,
        )
        self.seated, self.loose, self.lifted = (
            verdict.seated_steps,
            verdict.loose_steps,
            verdict.lifted,
        )
        return verdict
