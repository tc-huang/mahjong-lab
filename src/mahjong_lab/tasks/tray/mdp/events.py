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

"""The tray task's reset: common.mdp's, laying the tiles out with room kept
around every tile, or around the target alone
(TraySpec.room_around_every_tile), and naming the target in the tray
task's words; and, for domain randomization, front_cam moved off where the
scene puts it."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import EventTermCfg, ManagerTermBase

from mahjong_lab.layout import read_grasp, read_reach
from mahjong_lab.tasks.common.mdp import events as common
from mahjong_lab.tasks.common.sampling import Sampler
from mahjong_lab.tasks.tray.instruction import instruction
from mahjong_lab.tasks.tray.sampling import sampler
from mahjong_lab.tasks.tray.spec import TraySpec, tray_spec

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class lay_out(common.lay_out):
    def make_spec(self, env: ManagerBasedRLEnv) -> TraySpec:
        spec = tray_spec(env.cfg.num_tiles, env.cfg.faces)
        if env.cfg.target_radius_m is not None:
            spec = replace(spec, target_radius_m=env.cfg.target_radius_m)
        return replace(
            spec,
            grasp_spread_m=env.cfg.grasp_spread_m,
            tray_spread_m=env.cfg.tray_spread_m,
        )

    def make_sampler(self) -> Sampler:
        assert isinstance(self.spec, TraySpec)
        return sampler(self.spec, self.layout, read_reach(), read_grasp())

    def instruction(self, face_id: str) -> str:
        return instruction(face_id)


class move_front_cam(ManagerTermBase):
    """front_cam, per episode, shifted up to params["shift_m"] [m] along each
    of the scene's axes and turned up to params["turn_rad"] [rad] about each
    of its own, off the pose the scene gives it: the real camera's stand is
    set up again each session. The scene has no camera body to render from
    inside. Each environment's draw stays in shift (n, 3) and turn (n, 3),
    for the recording."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.camera = env.scene["front_cam"]
        self.nominal: tuple[torch.Tensor, torch.Tensor] | None = None
        n = env.num_envs
        self.shift = torch.zeros(n, 3, device=env.device)
        self.turn = torch.zeros(n, 3, device=env.device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | slice | None,
        shift_m: float,
        turn_rad: float,
    ) -> None:
        from isaaclab.utils.math import quat_from_euler_xyz, quat_mul

        if self.nominal is None:
            # Before any move: the first reset is every environment's.
            data = self.camera.data
            self.nominal = (
                data.pos_w.torch.clone(),
                data.quat_w_opengl.torch.clone(),
            )
        if env_ids is None or isinstance(env_ids, slice):
            # A reset of every environment passes slice(None).
            env_ids = torch.arange(env.num_envs, device=env.device)
        pos, quat = self.nominal
        n = len(env_ids)
        self.shift[env_ids] = (torch.rand(n, 3, device=env.device) * 2 - 1) * shift_m
        self.turn[env_ids] = (torch.rand(n, 3, device=env.device) * 2 - 1) * turn_rad
        turn = self.turn[env_ids]
        delta = quat_from_euler_xyz(turn[:, 0], turn[:, 1], turn[:, 2])
        self.camera.set_world_poses(
            pos[env_ids] + self.shift[env_ids],
            quat_mul(quat[env_ids], delta),
            env_ids=env_ids,
            convention="opengl",
        )
