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

"""The rack tasks' reset: the stand task's, naming the target in the rack
tasks' words; in a Rack task the target is then stood at the stand spot,
off it and turned as sampling.standing_start draws."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import EventTermCfg
from isaaclab.utils.math import matrix_from_quat, quat_from_matrix

from mahjong_lab.layout import read_stand
from mahjong_lab.tasks.common.mdp.events import env_indices
from mahjong_lab.tasks.common.success import face_corners
from mahjong_lab.tasks.rack.instruction import instruction
from mahjong_lab.tasks.rack.sampling import standing_rng, standing_start
from mahjong_lab.tasks.rack.spec import RackSpec, rack_spec
from mahjong_lab.tasks.stand.mdp.events import lay_out as stand_lay_out

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class lay_out(stand_lay_out):
    """The stand task's lay_out; laid_corners then holds the standing
    target's corners in a Rack task, and start_pos where the target starts
    either way."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.spot_xy = read_stand().spot_xy
        self.start_pos = torch.zeros(env.num_envs, 3, device=env.device)
        """The target's center at the start, in the world frame: laid face
        up on the pad, or standing at the spot."""

    def make_spec(self, env: ManagerBasedRLEnv) -> RackSpec:  # type: ignore[override]
        spec = rack_spec(env.cfg.num_tiles, env.cfg.faces, env.cfg.start_standing)
        spec = replace(spec, grasp_spread_m=env.cfg.grasp_spread_m)
        if env.cfg.target_radius_m is not None:
            spec = replace(spec, target_radius_m=env.cfg.target_radius_m)
        return spec

    def instruction(self, face_id: str) -> str:
        return instruction(face_id)

    def __call__(self, env: ManagerBasedRLEnv, env_ids: torch.Tensor | slice | None):
        super().__call__(env, env_ids)
        ids = env_indices(env, env_ids)
        assert isinstance(self.spec, RackSpec)
        if self.spec.start_standing:
            self.stand_targets(env, ids)
            return
        # Laid face up: its center is under its face's.
        laid_face = self.laid_corners[ids, 0].mean(dim=1)
        self.start_pos[ids] = laid_face - laid_face.new_tensor(
            [0.0, 0.0, self.layout.tile_size[2] / 2]
        )

    def stand_targets(self, env: ManagerBasedRLEnv, ids: torch.Tensor) -> None:
        """Moves each of ids' targets, laid on the pad, to stand at the spot,
        at rest on its end."""
        assert isinstance(self.spec, RackSpec)
        device = env.device
        poses = torch.zeros(len(ids), 7, device=device)
        for row, env_id in enumerate(ids.tolist()):
            rng = standing_rng(self.seed, env_id, int(self.episodes[env_id]) - 1)
            start = standing_start(self.spec, self.layout, self.spot_xy, rng)
            poses[row, :3] = torch.tensor(start.center, device=device)
            poses[row, 3:] = quat_from_matrix(
                torch.tensor(start.rotation(), dtype=torch.float32, device=device)
            )
        poses[:, :3] += env.scene.env_origins[ids]
        on_device = ids.to(device)
        targets = self.on_pad[on_device, 0]
        tiles = env.scene["tiles"]
        # One write per body: a write moves the same bodies in every
        # environment it names, and each environment's target is its own.
        for body in targets.unique().tolist():
            rows = (targets == body).nonzero().squeeze(-1)
            tiles.write_body_pose_to_sim_index(
                body_poses=poses[rows, None],
                body_ids=[body],
                env_ids=on_device[rows],
            )
        self.laid_corners[ids, 0] = face_corners(
            poses[:, :3], matrix_from_quat(poses[:, 3:]), self.layout.tile_size
        )
        self.start_pos[ids] = poses[:, :3]
