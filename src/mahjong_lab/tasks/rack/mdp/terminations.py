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

"""How a rack episode ends, by success.judge."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat

from mahjong_lab.layout import read_grasp, read_layout, read_rack, read_stand
from mahjong_lab.tasks.common.mdp.events import episode_term
from mahjong_lab.tasks.common.mdp.state import body_points, on_pad
from mahjong_lab.tasks.common.mdp.terminations import OutcomeTerm
from mahjong_lab.tasks.rack.spec import RackSpec
from mahjong_lab.tasks.rack.success import RackSite, Verdict, judge
from mahjong_lab.tasks.stand.success import Spot

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GRIPPER = "gripper"
"""The body the grasps' held centers are on, and the jaw's joint."""


class rack_outcome(OutcomeTerm):
    """One of judge's outcomes, given as params["outcome"]: "success",
    "pushed" or "dropped"."""

    def setup(self, env: ManagerBasedRLEnv) -> None:
        spec = episode_term(env).spec
        assert isinstance(spec, RackSpec)
        self.spec = spec
        rack = read_rack()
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
        self.site = RackSite(
            rack=self.layout.rack, released_rad=rack.released_rad, room=rack.keep_out
        )
        self.robot = SceneEntityCfg("robot", body_names=[GRIPPER])
        self.robot.resolve(env.scene)
        self.jaw = SceneEntityCfg("robot", joint_names=[GRIPPER])
        self.jaw.resolve(env.scene)
        # The stand grasp's, the tray's for a tile the stand grasp cannot
        # take, and the rack's top grasp's.
        self.held = torch.tensor(
            [
                stand.held_center_in_gripper,
                read_grasp().grasp_point_in_gripper,
                rack.held_center_in_gripper,
            ],
            device=env.device,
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
        origins = env.scene.env_origins
        held_center = body_points(env, self.robot, self.held) - origins[:, None]
        episode = episode_term(env)
        tile_pos, tile_quat = on_pad(env, episode)
        robot = env.scene["robot"]
        verdict = judge(
            self.spec,
            self.layout.tile_size,
            self.spot,
            self.site,
            seated_steps=self.seated,
            loose_steps=self.loose,
            lifted=self.lifted,
            held_center=held_center,
            gripper=robot.data.joint_pos.torch[:, self.jaw.joint_ids[0]],
            tile_pos=tile_pos - origins[:, None],
            tile_rot=matrix_from_quat(tile_quat),
            start_pos=episode.start_pos - origins,
            laid_corners=episode.laid_corners - origins[:, None, None],
        )
        self.seated, self.loose, self.lifted = (
            verdict.seated_steps,
            verdict.loose_steps,
            verdict.lifted,
        )
        return verdict
