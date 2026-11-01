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

"""What a tray task asks, and how it is judged: pick the named tile up off
the pad and put it in the tray's pocket.

Where each default comes from: each field's docstring, and
src/mahjong_lab/docs/tray.md, "Tray task".
"""

from dataclasses import dataclass

from mahjong_lab.tasks.common.spec import CONTROL_HZ, FACE_SETS


@dataclass(frozen=True)
class TraySpec:
    num_tiles: int
    """Tiles on the pad, the target among them."""
    copies_per_face: int = 2
    """Tiles spawned per face, at most a full set's count of it."""
    min_gap_m: float = 0.0
    """Least distance between two tiles on the pad; they may touch."""
    target_radius_m: float | None = None
    """The most the target's corners lie from the pan axis, short of where
    the arm grasps (grasp.json); None is that far, the whole pad, as the
    real tiles may lie anywhere on it. On PhysX, targets laid over the whole
    pad succeeded in 128 of 128 episodes, 2026-10-11."""
    keep_out_margin_m: float = 0.005
    """Added on every side to the rectangle the arm's colliders fill around
    a tile as it is grasped, which other tiles and the tray stay out of."""
    grasp_spread_m: float = 0.0
    """How much farther from the fixed jaw a varying policy's grasp may leave
    the tile than grasp.json's (scripted.grasp's TILE_OFF_FIXED_JAW_RANGE):
    the jaws then reach that much further along the tile's x, and the closing
    jaws slide it that much more, so the room grows by it."""
    tray_spread_m: float = 0.0
    """How far the tray's footprint may reach past layout.json's, the tray
    moved per episode (TrayEnvCfg.tray_pose_range): the tiles keep their
    room from the footprint grown by it."""
    room_around_every_tile: bool = True
    """Whether every tile keeps that room, as the owner chose: kept around
    the target alone, the empty room around it would tell it apart."""
    max_corner_shift_m: float = 0.001
    """How far a corner of another tile's face may move from where it was
    laid; the target moves as it is picked."""
    lift_m: float = 0.010
    """How far above where it was laid the target's center has to rise for
    it to have been picked up: past any jostle on the pad, short of a tile's
    thickness, so one dropped onto another tile counts as dropped."""
    in_hand_m: float = 0.011
    """How near the grasp point the target's center has to be for it to be
    in the hand: half the tile's width, beyond which the jaws no longer
    hold it across."""
    held_m: float = 0.020
    """How far from the grasp point the target's center may lie and still
    be held, for judging a drop: half the tile's length and the 4 mm it
    slides as the jaws close. A learned policy may grasp a tile near one
    end; in_hand_m judged such tiles dropped while they hung in the air,
    11 to 17 mm off, 8 of ACT's 50 evaluation episodes at 50,000 steps."""
    released_rad: float = 0.12
    """How far the jaws have to be open for a seated tile still between
    them to count as let go [rad]: v0's, 0.12 let the tile go and 0.10 left
    it wedged between the fingertips; the jaws stop at 0.098 on a held tile.
    pi0.5 left seated tiles between open jaws until the time ran out, 2 of
    84 episodes at 25K steps, 2026-10-14."""
    dwell_s: float = 1.0
    """How long the target has to sit in the pocket, out of the hand, to
    succeed, and to be out of the hand off the pocket to have dropped."""
    episode_length_s: float = 20.0
    """v0's TrayRect's; to revisit once the scripted demonstrations' times
    are known."""
    faces: tuple[str, ...] | None = None
    """The faces laid out, the target's and the decoys'; None is all 42."""

    @property
    def dwell_steps(self) -> int:
        return round(self.dwell_s * CONTROL_HZ)


def tray_spec(num_tiles: int, faces: str | None = None) -> TraySpec:
    """The spec of a task with num_tiles tiles, laying out all 42 faces, or
    one tile of each face in FACE_SETS[faces]."""
    if faces is None:
        return TraySpec(num_tiles=num_tiles)
    return TraySpec(num_tiles=num_tiles, copies_per_face=1, faces=FACE_SETS[faces])
