"""Whether a stand episode has succeeded or failed, one control step at a
time, batched over environments.

The tiles are those on the pad, the target first, as in the reach task's
sampling.Episode. Every input is in the scene's frame, the environment's
origin taken off. A tile's +y is the top of its glyph and its +z the
normal of its face. Rotations come as matrices, so no quaternion order is
assumed here.
"""

from dataclasses import dataclass

import torch

from env.mahjong.layout import Vec2, Vec3
from env.mahjong.tasks.reach.success import face_corners
from env.mahjong.tasks.stand.spec import StandSpec


@dataclass(frozen=True)
class Spot:
    """Where a tile is to stand, as the judge needs it."""

    xy: Vec2
    """The standing tile's center [m]."""
    pan_xy: Vec2
    """The shoulder_pan axis, which the face turns toward [m]."""
    floor_z: float
    """The top of what the tile stands on [m]."""


@dataclass(frozen=True)
class Verdict:
    standing_steps: torch.Tensor
    """(envs,) int: control steps in a row the target has stood at the spot
    out of the hand; the next step's input."""
    loose_steps: torch.Tensor
    """(envs,) int: control steps in a row the target, picked up, has been
    out of the hand, not standing at the spot; the next step's input."""
    lifted: torch.Tensor
    """(envs,) bool: whether the target has been picked up; the next step's
    input."""
    success: torch.Tensor
    """(envs,) bool: standing for dwell_steps, and no failure."""
    pushed: torch.Tensor
    """(envs,) bool: a corner of another tile's face moved farther than
    max_corner_shift_m from where it was laid."""
    dropped: torch.Tensor
    """(envs,) bool: picked up, then out of the hand, not standing at the
    spot, for dwell_steps: dropped on the way, or let go and fallen over."""

    @property
    def failure(self) -> torch.Tensor:
        return self.pushed | self.dropped


def standing(
    spec: StandSpec,
    tile_size: Vec3,
    spot: Spot,
    tile_pos: torch.Tensor,
    tile_rot: torch.Tensor,
) -> torch.Tensor:
    """v0's tile_standing: on its end at the spot, glyph upright and facing
    the pan axis; (envs,) from the tiles' centers, (envs, 3), and rotations,
    (envs, 3, 3)."""
    up_z = tile_rot[:, 2, 1].clamp(-1.0, 1.0)
    tilt = torch.rad2deg(torch.arccos(up_z))
    face = tile_rot[:, :2, 2]
    to_arm = tile_pos.new_tensor(spot.pan_xy) - tile_pos[:, :2]
    cross = face[:, 0] * to_arm[:, 1] - face[:, 1] * to_arm[:, 0]
    dot = (face * to_arm).sum(dim=-1)
    face_error = torch.rad2deg(torch.atan2(cross, dot))
    offset = (tile_pos[:, :2] - tile_pos.new_tensor(spot.xy)).norm(dim=-1)
    height = tile_pos[:, 2] - spot.floor_z - tile_size[1] / 2
    return (
        (tilt <= spec.max_tilt_deg)
        & (face_error.abs() <= spec.max_face_error_deg)
        & (offset <= spec.max_position_error_m)
        & (height.abs() <= spec.height_tolerance_m)
    )


def judge(
    spec: StandSpec,
    tile_size: Vec3,
    spot: Spot,
    *,
    standing_steps: torch.Tensor,
    loose_steps: torch.Tensor,
    lifted: torch.Tensor,
    held_center: torch.Tensor,
    tile_pos: torch.Tensor,
    tile_rot: torch.Tensor,
    laid_pos: torch.Tensor,
    laid_corners: torch.Tensor,
) -> Verdict:
    """One control step's verdict.

    Args:
        standing_steps, loose_steps, lifted: (envs,), the previous verdict's,
            zeros and False at reset.
        held_center: (envs, 3), where the stand grasp holds a tile's center.
        tile_pos: (envs, tiles, 3), the tiles' centers.
        tile_rot: (envs, tiles, 3, 3), the tiles' rotations.
        laid_pos: (envs, 3), the target's center once laid and settled.
        laid_corners: (envs, tiles, 4, 3), face_corners once laid and
            settled.
    """
    target_pos, target_rot = tile_pos[:, 0], tile_rot[:, 0]
    in_hand = (target_pos - held_center).norm(dim=-1) <= spec.in_hand_m
    lifted = lifted | (target_pos[:, 2] - laid_pos[:, 2] >= spec.lift_m)
    stands = standing(spec, tile_size, spot, target_pos, target_rot)
    standing_steps = torch.where(stands & ~in_hand, standing_steps + 1, 0)
    loose = lifted & ~in_hand & ~stands
    loose_steps = torch.where(loose, loose_steps + 1, 0)
    shift = (face_corners(tile_pos, tile_rot, tile_size) - laid_corners).norm(dim=-1)
    pushed = (shift[:, 1:] > spec.max_corner_shift_m).flatten(1).any(dim=1)
    dropped = loose_steps >= spec.dwell_steps
    return Verdict(
        standing_steps=standing_steps,
        loose_steps=loose_steps,
        lifted=lifted,
        success=(standing_steps >= spec.dwell_steps) & ~pushed & ~dropped,
        pushed=pushed,
        dropped=dropped,
    )
