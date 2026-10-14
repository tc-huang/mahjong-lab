"""Whether a tray episode has succeeded or failed, one control step at a
time, batched over environments.

The tiles are those on the pad, the target first, as in the reach task's
sampling.Episode. Every input is in the scene's frame, the environment's
origin taken off, as the layout's tray is; the tray is square to its axes. Rotations come as matrices, so no quaternion order is assumed
here.
"""

from dataclasses import dataclass

import torch

from env.mahjong.layout import Tray, Vec3
from env.mahjong.tasks.reach.success import face_corners
from env.mahjong.tasks.tray.spec import TraySpec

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


def in_pocket(
    tile_pos: torch.Tensor, tile_rot: torch.Tensor, tile_size: Vec3, tray: Tray
) -> torch.Tensor:
    """Whether each tile's four bottom corners lie within the pocket's
    outline, (envs,), from tiles' centers (envs, 3) and rotations
    (envs, 3, 3)."""
    w, h, t = (s / 2 for s in tile_size)
    local = tile_pos.new_tensor([[-w, -h, -t], [w, -h, -t], [w, h, -t], [-w, h, -t]])
    bottom = tile_pos[:, None, :] + torch.einsum("eij,kj->eki", tile_rot, local)
    offset = bottom[..., :2] - tile_pos.new_tensor(tray.pose.pos[:2])
    half = tile_pos.new_tensor(tray.pocket_size) / 2 + POCKET_SLACK_M
    return (offset.abs() <= half).all(dim=-1).all(dim=-1)


def seated(
    tile_pos: torch.Tensor, tile_rot: torch.Tensor, tile_size: Vec3, tray: Tray
) -> torch.Tensor:
    """v0's tile_seated: within the pocket's outline, its center at the
    seated height, and tilted no more than the tray allows; (envs,)."""
    height = tile_pos[:, 2] - tray.pose.pos[2] - tray.seated_tile_center_z
    tilt = torch.rad2deg(torch.arccos(tile_rot[:, 2, 2].clamp(-1.0, 1.0)))
    return (
        in_pocket(tile_pos, tile_rot, tile_size, tray)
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
    """
    target_pos, target_rot = tile_pos[:, 0], tile_rot[:, 0]
    in_hand = (target_pos - grasp_point).norm(dim=-1) <= spec.in_hand_m
    lifted = lifted | (target_pos[:, 2] - laid_pos[:, 2] >= spec.lift_m)
    let_go = ~in_hand | (gripper >= spec.released_rad)
    sits = seated(target_pos, target_rot, tile_size, tray) & let_go
    seated_steps = torch.where(sits, seated_steps + 1, 0)
    held = (target_pos - grasp_point).norm(dim=-1) <= spec.held_m
    loose = lifted & ~held & ~in_pocket(target_pos, target_rot, tile_size, tray)
    loose_steps = torch.where(loose, loose_steps + 1, 0)
    shift = (face_corners(tile_pos, tile_rot, tile_size) - laid_corners).norm(dim=-1)
    pushed = (shift[:, 1:] > spec.max_corner_shift_m).flatten(1).any(dim=1)
    dropped = loose_steps >= spec.dwell_steps
    return Verdict(
        seated_steps=seated_steps,
        loose_steps=loose_steps,
        lifted=lifted,
        success=(seated_steps >= spec.dwell_steps) & ~pushed & ~dropped,
        pushed=pushed,
        dropped=dropped,
    )
