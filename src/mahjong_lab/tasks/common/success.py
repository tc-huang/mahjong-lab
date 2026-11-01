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

"""What judging every mahjong task shares, batched over environments."""

import torch

from mahjong_lab.layout import Vec3


def face_corners(
    tile_pos: torch.Tensor, tile_rot: torch.Tensor, tile_size: Vec3
) -> torch.Tensor:
    """The four corners of each tile's face, (..., 4, 3), from the tiles'
    centers (..., 3) and rotations (..., 3, 3)."""
    w, h, t = (s / 2 for s in tile_size)
    local = tile_pos.new_tensor([[-w, -h, t], [w, -h, t], [w, h, t], [-w, h, t]])
    return tile_pos[..., None, :] + torch.einsum("...ij,kj->...ki", tile_rot, local)


def tiles_pushed(
    tile_pos: torch.Tensor,
    tile_rot: torch.Tensor,
    tile_size: Vec3,
    laid_corners: torch.Tensor,
    max_shift_m: float,
) -> torch.Tensor:
    """Whether a corner of any of each environment's tiles' faces moved
    farther than max_shift_m from where it was laid, (envs,), from (envs,
    tiles, ...) inputs as face_corners takes them and laid_corners (envs,
    tiles, 4, 3)."""
    shift = (face_corners(tile_pos, tile_rot, tile_size) - laid_corners).norm(dim=-1)
    return (shift > max_shift_m).flatten(1).any(dim=1)
