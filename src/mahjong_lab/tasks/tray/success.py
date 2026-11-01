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

"""Whether a tray episode has succeeded or failed, one control step at a
time, batched over environments.

The tiles are those on the pad, the target first, as in
common.sampling.Episode. Every input is in the scene's frame, the environment's
origin taken off, as the layout's tray is. The tray stands where the layout
puts it, square to the scene's axes, unless each environment's is given,
tray_pos (envs, 3) and tray_rot (envs, 3, 3), as a moving tray's
(tasks.tray.pose). Rotations come as matrices, so no quaternion order is
assumed here.
"""

from dataclasses import dataclass

import torch

from mahjong_lab.layout import Tray, Vec3
from mahjong_lab.tasks.common.success import tiles_pushed
from mahjong_lab.tasks.tray.spec import TraySpec

POCKET_SLACK_M = 0.0005
"""v0's tile_seated's: how far a bottom corner may lie past the pocket's
outline, for the contact's give."""


@dataclass(frozen=True)
class Verdict:
    seated_steps: torch.Tensor
    """(envs,) int: control steps in a row the target has sat in the pocket
    let go, out of the hand or between open jaws; the next step's input."""
    loose_steps: torch.Tensor
    """(envs,) int: control steps in a row the target, picked up, has been
    neither held nor in the pocket; the next step's input."""
    lifted: torch.Tensor
    """(envs,) bool: whether the target has been picked up; the next step's
    input."""
    success: torch.Tensor
    """(envs,) bool: seated for dwell_steps, and no failure."""
    pushed: torch.Tensor
    """(envs,) bool: a corner of another tile's face moved farther than
    max_corner_shift_m from where it was laid."""
    dropped: torch.Tensor
    """(envs,) bool: picked up, then for dwell_steps neither held (within
    held_m of the grasp point) nor in the pocket."""

    @property
    def failure(self) -> torch.Tensor:
        return self.pushed | self.dropped


def tray_pose(
    tile_pos: torch.Tensor,
    tray: Tray,
    tray_pos: torch.Tensor | None,
    tray_rot: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Each environment's tray position, (envs, 3), the layout's if none is
    given, and its rotation, None for square to the scene."""
    if tray_pos is None:
        tray_pos = tile_pos.new_tensor(tray.pose.pos).expand(len(tile_pos), 3)
    return tray_pos, tray_rot


def in_pocket(
    tile_pos: torch.Tensor,
    tile_rot: torch.Tensor,
    tile_size: Vec3,
    tray: Tray,
    tray_pos: torch.Tensor | None = None,
    tray_rot: torch.Tensor | None = None,
) -> torch.Tensor:
    """Whether each tile's four bottom corners lie within the pocket's
    outline, (envs,), from tiles' centers (envs, 3) and rotations
    (envs, 3, 3)."""
    tray_pos, tray_rot = tray_pose(tile_pos, tray, tray_pos, tray_rot)
    w, h, t = (s / 2 for s in tile_size)
    local = tile_pos.new_tensor([[-w, -h, -t], [w, -h, -t], [w, h, -t], [-w, h, -t]])
    bottom = tile_pos[:, None, :] + torch.einsum("eij,kj->eki", tile_rot, local)
    offset3 = bottom - tray_pos[:, None, :]
    if tray_rot is not None:
        # Into the tray's frame, where the pocket is square.
        offset3 = torch.einsum("eji,ekj->eki", tray_rot, offset3)
    offset = offset3[..., :2]
    half = tile_pos.new_tensor(tray.pocket_size) / 2 + POCKET_SLACK_M
    return (offset.abs() <= half).all(dim=-1).all(dim=-1)


def seated(
    tile_pos: torch.Tensor,
    tile_rot: torch.Tensor,
    tile_size: Vec3,
    tray: Tray,
    tray_pos: torch.Tensor | None = None,
    tray_rot: torch.Tensor | None = None,
) -> torch.Tensor:
    """v0's tile_seated: within the pocket's outline, its center at the
    seated height, and tilted no more than the tray allows; (envs,). A
    moving tray only turns about the vertical, so the tilt is the scene's."""
    tray_pos, tray_rot = tray_pose(tile_pos, tray, tray_pos, tray_rot)
    height = tile_pos[:, 2] - tray_pos[:, 2] - tray.seated_tile_center_z
    tilt = torch.rad2deg(torch.arccos(tile_rot[:, 2, 2].clamp(-1.0, 1.0)))
    return (
        in_pocket(tile_pos, tile_rot, tile_size, tray, tray_pos, tray_rot)
        & (height.abs() <= tray.seated_height_tolerance)
        & (tilt <= tray.max_tilt_deg)
    )


def judge(
    spec: TraySpec,
    tile_size: Vec3,
    tray: Tray,
    *,
    seated_steps: torch.Tensor,
    loose_steps: torch.Tensor,
    lifted: torch.Tensor,
    grasp_point: torch.Tensor,
    gripper: torch.Tensor,
    tile_pos: torch.Tensor,
    tile_rot: torch.Tensor,
    laid_pos: torch.Tensor,
    laid_corners: torch.Tensor,
    tray_pos: torch.Tensor | None = None,
    tray_rot: torch.Tensor | None = None,
) -> Verdict:
    """One control step's verdict.

    Args:
        seated_steps, loose_steps, lifted: (envs,), the previous verdict's,
            zeros and False at reset.
        grasp_point: (envs, 3), where the gripper holds a tile's center.
        gripper: (envs,), the gripper joint's position [rad].
        tile_pos: (envs, tiles, 3), the tiles' centers.
        tile_rot: (envs, tiles, 3, 3), the tiles' rotations.
        laid_pos: (envs, 3), the target's center once laid and settled.
        laid_corners: (envs, tiles, 4, 3), face_corners once laid and
            settled.
        tray_pos, tray_rot: each environment's tray, if it moves.
    """
    target_pos, target_rot = tile_pos[:, 0], tile_rot[:, 0]
    in_hand = (target_pos - grasp_point).norm(dim=-1) <= spec.in_hand_m
    lifted = lifted | (target_pos[:, 2] - laid_pos[:, 2] >= spec.lift_m)
    let_go = ~in_hand | (gripper >= spec.released_rad)
    sits = seated(target_pos, target_rot, tile_size, tray, tray_pos, tray_rot) & let_go
    seated_steps = torch.where(sits, seated_steps + 1, 0)
    held = (target_pos - grasp_point).norm(dim=-1) <= spec.held_m
    pocketed = in_pocket(target_pos, target_rot, tile_size, tray, tray_pos, tray_rot)
    loose = lifted & ~held & ~pocketed
    loose_steps = torch.where(loose, loose_steps + 1, 0)
    # The target is picked up, so only the others count.
    pushed = tiles_pushed(
        tile_pos[:, 1:],
        tile_rot[:, 1:],
        tile_size,
        laid_corners[:, 1:],
        spec.max_corner_shift_m,
    )
    dropped = loose_steps >= spec.dwell_steps
    return Verdict(
        seated_steps=seated_steps,
        loose_steps=loose_steps,
        lifted=lifted,
        success=(seated_steps >= spec.dwell_steps) & ~pushed & ~dropped,
        pushed=pushed,
        dropped=dropped,
    )
