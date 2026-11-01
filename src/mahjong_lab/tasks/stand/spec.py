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

"""What a stand task asks, and how it is judged: pick the named tile up off
the pad and stand it on its end at the stand spot, facing the arm, either
end up unless either_end_up is off.

Where each default comes from: each field's docstring, and
src/mahjong_lab/docs/stand.md, "Stand task".
"""

from dataclasses import dataclass

from mahjong_lab.layout import Vec2
from mahjong_lab.tasks.common.spec import CONTROL_HZ, FACE_SETS


@dataclass(frozen=True)
class StandSpec:
    num_tiles: int
    """Tiles on the pad, the target among them."""
    copies_per_face: int = 2
    """Tiles spawned per face, at most a full set's count of it."""
    min_gap_m: float = 0.0
    """Least distance between two tiles on the pad; they may touch."""
    target_radius_m: float | None = None
    """The most the target's corners lie from the pan axis, short of where
    the arm grasps (grasp.json); None is that far, the whole pad, as the
    tray task's."""
    keep_out_margin_m: float = 0.005
    """Added on every side to the rectangle the arm's colliders fill around
    a tile as it is grasped, which other tiles and the stand spot's room
    stay out of; the tray task's."""
    grasp_spread_m: float = 0.0
    """How much farther from the fixed jaw a varying policy's first grasp
    may leave the tile than grasp.json's, as TraySpec's: the jaws reach that
    much further along the tile's x, so the room grows by it."""
    room_around_every_tile: bool = True
    """Whether every tile keeps that room, as the tray task's: kept around
    the target alone, the empty room around it would tell it apart."""
    max_corner_shift_m: float = 0.001
    """How far a corner of another tile's face may move from where it was
    laid; the target moves as it is picked."""
    lift_m: float = 0.010
    """How far above where it was laid the target's center has to rise for
    it to have been picked up; the tray task's."""
    in_hand_m: float = 0.011
    """How near the stand grasp's held center the target's center has to be
    for it to be in the hand: half the tile's width; the tray task's."""
    dwell_s: float = 1.0
    """How long the target has to stand at the spot, out of the hand, to
    succeed, and to be out of the hand, not standing there, to have
    dropped."""
    episode_length_s: float = 45.0
    """v0's Stand's 30 s, raised: on Newton the scripted demonstrations
    take 10 to 12 s where the stand grasp takes the tile off the pad, and
    up to about 30 s where they set it down and take it again."""
    spot_from_pan_m: Vec2 = (0.135, 0.170)
    """Where the standing tile's center is to be, from the pan axis [m]: on
    the box's base board off the pad's +y side, the arm's left, front_cam's
    right; within the 0.214 to 0.222 m from the pan axis where the arm tips
    a tile up to STAND_TILT and backs out; its corners at least 5.4 mm off
    the pad's side, which a standing tile that touched it rocked on; 4.6 px
    inside front_cam's frame. stand.json records the room it keeps."""
    max_tilt_deg: float = 10.0
    """v0's tile_standing: how far the glyph's up may lean from vertical."""
    either_end_up: bool = True
    """Whether a tile stood on either end counts, the top of its glyph up or
    down. front_cam barely tells the ends of the white dragon, two dots, two
    bamboo and red dragon apart, and pi0.5 learned which way no glyph
    points (experiments/mahjong/v1_pi05_standrack07_direct500_expert_zh_hant.md);
    the scripted policies take the tile by the end that needs the wrist
    turned least. The datasets recorded before 2026-10-26 stood every glyph
    upright."""
    max_face_error_deg: float = 20.0
    """v0's: how far the face may turn from the pan axis, about vertical."""
    max_position_error_m: float = 0.02
    """v0's: how far the center may lie from the spot."""
    height_tolerance_m: float = 0.002
    """v0's: how far the center may lie from where it stands on its end."""
    faces: tuple[str, ...] | None = None
    """The faces laid out, the target's and the decoys'; None is all 42."""

    @property
    def dwell_steps(self) -> int:
        return round(self.dwell_s * CONTROL_HZ)


def stand_spec(num_tiles: int, faces: str | None = None) -> StandSpec:
    """The spec of a task with num_tiles tiles, laying out all 42 faces, or
    one tile of each face in FACE_SETS[faces]."""
    if faces is None:
        return StandSpec(num_tiles=num_tiles)
    return StandSpec(num_tiles=num_tiles, copies_per_face=1, faces=FACE_SETS[faces])
