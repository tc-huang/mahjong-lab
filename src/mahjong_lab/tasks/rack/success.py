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

"""Whether a rack episode has succeeded or failed, one control step at a
time, batched over environments.

The tiles are those on the pad, the target first, as in
common.sampling.Episode; in a Rack task the target starts standing at the
stand spot. Every input is in the scene's frame, the environment's origin
taken off. A tile's +y is the top of its glyph and its +z the normal of
its face. Tile rotations come as matrices, so no quaternion order is
assumed for them; the rack's pose is the layout's, (x, y, z, w).

Seated is v0's tiles_in_rack for one tile, judged in the rack's own frame.
The rack stands turned half a turn, so v0's glyph toward the lip, the
rack's -x, is toward front_cam, the scene's +x, and v0's judge applies as
it is.
"""

from dataclasses import dataclass

import torch

from mahjong_lab.layout import Rack, Vec2, Vec3
from mahjong_lab.tasks.common.success import face_corners
from mahjong_lab.tasks.rack.spec import RackSpec
from mahjong_lab.tasks.stand.success import Spot, either_end, inside, standing


@dataclass(frozen=True)
class RackSite:
    """Where a tile is to go, as the judge needs it."""

    rack: Rack
    released_rad: float
    """How far the jaws have to be open for a seated tile still between
    them to count as let go [rad] (rack.json): pi0.5 left seated tiles
    between open jaws until the time ran out in the tray task."""
    room: tuple[Vec2, ...] = ()
    """The rack's room (rack.json), where a tile out of the hand is not
    dropped: on its way into the rack, or seated in it."""


@dataclass(frozen=True)
class Seat:
    """Where tiles sit against the rack's groove, (envs,) each, as v0's
    Rack.seat and row_gaps measure it."""

    across: torch.Tensor
    """The center's distance down the floor from the groove's front foot,
    toward the back wall [m]."""
    height_error: torch.Tensor
    """The center's height above the floor, along its normal, less half
    the tile's height, where it rests on its end [m]."""
    lean_error: torch.Tensor
    """How far the glyph's up leans back past the floor's slope [deg]."""
    face_error: torch.Tensor
    """How far the face turns from square to the rack, facing its lip
    [deg]."""
    stop_gap: torch.Tensor
    """From the stop's face to the tile's side, by its center [m]."""


def rotation(quat: tuple[float, float, float, float]) -> torch.Tensor:
    """The rotation matrix, (3, 3), of a quaternion (x, y, z, w)."""
    x, y, z, w = quat
    return torch.tensor(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def seat(
    rack: Rack, tile_size: Vec3, tile_pos: torch.Tensor, tile_rot: torch.Tensor
) -> Seat:
    """Where each tile sits, from their centers, (envs, 3), and rotations,
    (envs, 3, 3), in the scene's frame."""
    to_rack = rotation(rack.pose.rot).to(tile_pos).T
    center = (tile_pos - tile_pos.new_tensor(rack.pose.pos)) @ to_rack.T
    rot = to_rack @ tile_rot
    offset = center[:, [0, 2]] - tile_pos.new_tensor(rack.floor_origin_xz)
    along = tile_pos.new_tensor(rack.floor_along_xz)
    normal = tile_pos.new_tensor(rack.floor_normal_xz)
    up, face = rot[:, :, 1], rot[:, :, 2]
    width, height, _ = tile_size
    return Seat(
        across=offset @ along,
        height_error=offset @ normal - height / 2,
        lean_error=torch.rad2deg(torch.atan2(up[:, 0], up[:, 2])) - rack.lean_deg,
        face_error=torch.rad2deg(torch.atan2(face[:, 1], -face[:, 0])),
        stop_gap=rack.stop_face_y - center[:, 1] - width / 2,
    )


def seated(
    spec: RackSpec,
    tile_size: Vec3,
    rack: Rack,
    tile_pos: torch.Tensor,
    tile_rot: torch.Tensor,
) -> torch.Tensor:
    """v0's tiles_in_rack for one tile: in the groove, on its floor, leaning
    back with it, glyph upright or, if spec.either_end_up, on either end, its
    face square to the lip, against the stop; (envs,)."""
    if spec.either_end_up:
        tile_rot = either_end(tile_rot)
    at = seat(rack, tile_size, tile_pos, tile_rot)
    half = tile_size[2] / 2
    return (
        (at.across >= half - spec.groove_slack_m)
        & (at.across <= rack.groove_width - half + spec.groove_slack_m)
        & (at.height_error.abs() <= spec.seat_height_tolerance_m)
        & (at.lean_error.abs() <= spec.max_lean_error_deg)
        & (at.face_error.abs() <= spec.max_face_yaw_error_deg)
        & (at.stop_gap >= spec.min_stop_gap_m)
        & (at.stop_gap <= spec.max_stop_gap_m)
    )


@dataclass(frozen=True)
class Verdict:
    seated_steps: torch.Tensor
    """(envs,) int: control steps in a row the target has sat in the rack
    let go, out of the hand or between open jaws; the next step's input."""
    loose_steps: torch.Tensor
    """(envs,) int: control steps in a row the target, picked up, has been
    out of the hand, neither standing at the spot nor in either room; the
    next step's input."""
    lifted: torch.Tensor
    """(envs,) bool: whether the target has been picked up; the next step's
    input."""
    success: torch.Tensor
    """(envs,) bool: seated for dwell_steps, and no failure."""
    pushed: torch.Tensor
    """(envs,) bool: a corner of another tile's face moved farther than
    max_corner_shift_m from where it was laid."""
    dropped: torch.Tensor
    """(envs,) bool: picked up, then loose for dwell_steps. A tile fallen
    over at the spot or beside the rack lies in a room: its episode times
    out."""

    @property
    def failure(self) -> torch.Tensor:
        return self.pushed | self.dropped


def judge(
    spec: RackSpec,
    tile_size: Vec3,
    spot: Spot,
    site: RackSite,
    *,
    seated_steps: torch.Tensor,
    loose_steps: torch.Tensor,
    lifted: torch.Tensor,
    held_center: torch.Tensor,
    gripper: torch.Tensor,
    tile_pos: torch.Tensor,
    tile_rot: torch.Tensor,
    start_pos: torch.Tensor,
    laid_corners: torch.Tensor,
) -> Verdict:
    """One control step's verdict.

    Args:
        seated_steps, loose_steps, lifted: (envs,), the previous verdict's,
            zeros and False at reset.
        held_center: (envs, k, 3), where each of the policy's k grasps
            holds a tile's center; a tile near any is in the hand.
        gripper: (envs,), the gripper joint's position [rad].
        tile_pos: (envs, tiles, 3), the tiles' centers.
        tile_rot: (envs, tiles, 3, 3), the tiles' rotations.
        start_pos: (envs, 3), the target's center at the start, settled:
            laid on the pad, or standing at the spot.
        laid_corners: (envs, tiles, 4, 3), face_corners at the start,
            settled.
    """
    target_pos, target_rot = tile_pos[:, 0], tile_rot[:, 0]
    near = (target_pos[:, None] - held_center).norm(dim=-1)
    in_hand = near.amin(dim=-1) <= spec.in_hand_m
    lifted = lifted | (target_pos[:, 2] - start_pos[:, 2] >= spec.lift_m)
    let_go = ~in_hand | (gripper >= site.released_rad)
    sits = seated(spec, tile_size, site.rack, target_pos, target_rot) & let_go
    seated_steps = torch.where(sits, seated_steps + 1, 0)
    stands = standing(spec, tile_size, spot, target_pos, target_rot)
    roomed = inside(target_pos[:, :2], spot.room) | inside(target_pos[:, :2], site.room)
    loose = lifted & ~in_hand & ~stands & ~roomed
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
