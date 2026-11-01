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

"""What the termination terms read of the scene, in the world frame."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.utils.math import quat_apply

from mahjong_lab.layout import Vec3

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg

    from mahjong_lab.tasks.common.mdp.events import lay_out


def on_pad(
    env: ManagerBasedRLEnv, episode: lay_out
) -> tuple[torch.Tensor, torch.Tensor]:
    """The positions (envs, tiles, 3) and quaternions (envs, tiles, 4) of
    the tiles on each environment's pad, the target first."""
    tiles = env.scene["tiles"]
    ids = episode.on_pad[..., None]
    pos = torch.gather(tiles.data.body_link_pos_w.torch, 1, ids.expand(-1, -1, 3))
    quat = torch.gather(tiles.data.body_link_quat_w.torch, 1, ids.expand(-1, -1, 4))
    return pos, quat


def laid_target(episode: lay_out, tile_size: Vec3) -> torch.Tensor:
    """Where each environment's target's center was laid, (envs, 3): face
    up, so under its face's center."""
    laid_face = episode.laid_corners[:, 0].mean(dim=1)
    return laid_face - laid_face.new_tensor([0.0, 0.0, tile_size[2] / 2])


def body_points(
    env: ManagerBasedRLEnv, body: SceneEntityCfg, points: torch.Tensor
) -> torch.Tensor:
    """points (k, 3), fixed in the robot's body's link frame, in the world
    frame, (envs, k, 3); body names one body, resolved."""
    robot = env.scene["robot"]
    index = body.body_ids[0]
    pos = robot.data.body_link_pos_w.torch[:, index]
    quat = robot.data.body_link_quat_w.torch[:, index]
    k = len(points)
    return pos[:, None] + quat_apply(
        quat[:, None].expand(-1, k, -1).reshape(-1, 4),
        points.expand(len(pos), -1, -1).reshape(-1, 3),
    ).reshape(len(pos), k, 3)
