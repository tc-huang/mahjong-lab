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

"""Whether a reach episode has succeeded or failed, one control step at a
time, batched over environments.

The tiles are those on the pad, the target first, as in common.sampling.Episode.
Every input is in one shared frame. Rotations come as matrices, so no
quaternion order is assumed here. The env's success term also needs the
dwell to lie at or after the episode's judged_from step
(mdp.terminations.reach_outcome), which a scripted policy's pushes set.
"""

from dataclasses import dataclass

import torch

from mahjong_lab.layout import Vec3
from mahjong_lab.tasks.common.success import tiles_pushed
from mahjong_lab.tasks.reach.spec import ReachSpec


@dataclass(frozen=True)
class Verdict:
    held_steps: torch.Tensor
    """(envs, tiles) int: control steps in a row the tip has stayed over
    each tile's face; the next step's input."""
    success: torch.Tensor
    """(envs,) bool: over the target for dwell_steps, and no failure."""
    pushed: torch.Tensor
    """(envs,) bool: a corner of a face moved farther than
    max_corner_shift_m from where it was laid."""
    wrong_tile: torch.Tensor
    """(envs,) bool: over another tile for dwell_steps."""

    @property
    def failure(self) -> torch.Tensor:
        return self.pushed | self.wrong_tile


def over_faces(
    tip: torch.Tensor,
    tile_pos: torch.Tensor,
    tile_rot: torch.Tensor,
    tile_size: Vec3,
    height_band: tuple[float, float],
) -> torch.Tensor:
    """Whether the tip (envs, 3) is over each tile's face, (envs, tiles):
    within the face's outline and height_band above it, in the tile's own
    frame."""
    w, h, t = (s / 2 for s in tile_size)
    local = torch.einsum("...ji,...j->...i", tile_rot, tip[:, None, :] - tile_pos)
    above = local[..., 2] - t
    return (
        (local[..., 0].abs() <= w)
        & (local[..., 1].abs() <= h)
        & (above >= height_band[0])
        & (above <= height_band[1])
    )


def judge(
    spec: ReachSpec,
    tile_size: Vec3,
    *,
    held_steps: torch.Tensor,
    tip: torch.Tensor,
    tile_pos: torch.Tensor,
    tile_rot: torch.Tensor,
    laid_corners: torch.Tensor,
) -> Verdict:
    """One control step's verdict.

    Args:
        held_steps: (envs, tiles), the previous verdict's, zeros at reset.
        tip: (envs, 3), the fixed jaw's tip.
        tile_pos: (envs, tiles, 3), the tiles' centers.
        tile_rot: (envs, tiles, 3, 3), the tiles' rotations.
        laid_corners: (envs, tiles, 4, 3), face_corners once the laid
            tiles have settled.
    """
    holding = over_faces(tip, tile_pos, tile_rot, tile_size, spec.height_band_m)
    held_steps = torch.where(holding, held_steps + 1, 0)
    dwelt = held_steps >= spec.dwell_steps
    pushed = tiles_pushed(
        tile_pos, tile_rot, tile_size, laid_corners, spec.max_corner_shift_m
    )
    wrong_tile = dwelt[:, 1:].any(dim=1)
    return Verdict(
        held_steps=held_steps,
        success=dwelt[:, 0] & ~pushed & ~wrong_tile,
        pushed=pushed,
        wrong_tile=wrong_tile,
    )
