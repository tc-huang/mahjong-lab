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

"""What a rack task asks, and how it is judged: stand the named tile up at
the stand spot as the stand task does, then take it from above and put it
in the rack, glyph toward front_cam, against the stop.

A StandRack task starts as the stand task, the tiles laid on the pad; a
Rack task starts where the stand task ends, the target standing at the
stand spot. Both are judged the same: the stand task's spec, which lays
the tiles out and judges a tile standing at the spot, with the rack's
added.

Where each default comes from: src/mahjong_lab/docs/rack.md.
"""

from dataclasses import dataclass

from mahjong_lab.tasks.common.spec import FACE_SETS
from mahjong_lab.tasks.stand.spec import StandSpec

RACK_EPISODE_LENGTH_S = 25.0
"""A Rack task's time limit, provisional, as rack_zh_hant.md sets it: the
rack's part is to be timed by its scripted policy."""


@dataclass(frozen=True)
class RackSpec(StandSpec):
    start_standing: bool = False
    """Whether an episode starts with the target already standing at the
    stand spot, glyph toward the arm (a Rack task), rather than laid on the
    pad (a StandRack task). The decoys lie on the pad either way."""
    start_offset_m: float = 0.005
    """How far the standing target's center may start off the stand spot,
    along each of the scene's x and y, uniformly: the range a top grasp was
    verified for on 2026-10-11, 45 of 45 kinematically and 8 of 8 on
    Newton; the stand task leaves it 0.6 to 2.3 mm off."""
    start_yaw_deg: float = 10.0
    """How far the standing target's face may start turned from the pan
    axis, uniformly; verified as start_offset_m. The stand task leaves it
    -1.7° to +1.8° off."""
    groove_slack_m: float = 0.0005
    """v0's tiles_in_rack: how far the tile's center may lie past where it
    rests against either wall, across the groove, for the contact's give."""
    seat_height_tolerance_m: float = 0.0015
    """v0's: how far the center may lie from resting on the groove's floor,
    along the floor's normal."""
    max_lean_error_deg: float = 4.0
    """v0's: how far the glyph's up may lean from the floor's slope, back
    toward the back wall."""
    max_face_yaw_error_deg: float = 10.0
    """v0's: how far the face may turn from square to the rack, about the
    floor's normal, facing the lip; turned half a turn, the rack's lip is
    toward front_cam."""
    min_stop_gap_m: float = -0.001
    """v0's: the least gap from the stop's face to the tile's side, by its
    center; below 0, the tile turned a little reaches past its center."""
    max_stop_gap_m: float = 0.002
    """v0's: the most gap from the stop's face to the tile's side."""
    episode_length_s: float = 70.0
    """A StandRack task's time limit, provisional, as rack_zh_hant.md sets
    it: standing the tile up takes up to 34 s on Newton where the scripted
    policy regrasps it, and the rack's part is not timed yet. A Rack task's
    is RACK_EPISODE_LENGTH_S."""


def rack_spec(
    num_tiles: int, faces: str | None = None, start_standing: bool = False
) -> RackSpec:
    """The spec of a task with num_tiles tiles, laying out all 42 faces, or
    one tile of each face in FACE_SETS[faces]; a Rack task's if
    start_standing, a StandRack task's otherwise."""
    length = RACK_EPISODE_LENGTH_S if start_standing else RackSpec.episode_length_s
    if faces is None:
        return RackSpec(
            num_tiles=num_tiles, start_standing=start_standing, episode_length_s=length
        )
    return RackSpec(
        num_tiles=num_tiles,
        copies_per_face=1,
        faces=FACE_SETS[faces],
        start_standing=start_standing,
        episode_length_s=length,
    )
