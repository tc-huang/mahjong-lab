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

"""What a reach task asks, and how it is judged.

Where each default comes from: src/mahjong_lab/docs/design.md, "Parameter
sources".
"""

from dataclasses import dataclass

from mahjong_lab.tasks.common.spec import CONTROL_HZ, FACE_SETS


@dataclass(frozen=True)
class ReachSpec:
    num_tiles: int
    """Tiles on the pad, the target among them; 1 to MAX_TILES."""
    copies_per_face: int = 2
    """Tiles spawned per face, at most a full set's count of it."""
    min_gap_m: float = 0.0
    """Least distance between two tiles on the pad; they may touch."""
    height_band_m: tuple[float, float] = (-0.001, 0.010)
    """The tip's height above the target's face, along the tile's +z. The
    lower bound allows the tip resting on the face, as the engines let a
    contact sink a little."""
    max_corner_shift_m: float = 0.001
    """How far a corner of a tile's face may move from where it was laid."""
    dwell_s: float = 1.0
    """How long the tip has to stay over the target to succeed. Staying
    within the face and the height band that long is what counts as
    stopping; how fast the joints turn is not judged."""
    episode_length_s: float = 10.0
    """A policy that finds the target settles within about 2 s (pi0.5 on
    Reach7V0Faces); the scripted demonstrations end within about 3 s."""
    faces: tuple[str, ...] | None = None
    """The faces laid out, the target's and the decoys'; None is all 42."""

    @property
    def dwell_steps(self) -> int:
        """dwell_s in control steps, counted rather than summed so that
        float error cannot drop the last one."""
        return round(self.dwell_s * CONTROL_HZ)


def reach_spec(num_tiles: int, faces: str | None = None) -> ReachSpec:
    """The spec of a task with num_tiles tiles, laying out all 42 faces, or
    one tile of each face in FACE_SETS[faces]."""
    if faces is None:
        return ReachSpec(num_tiles=num_tiles)
    return ReachSpec(num_tiles=num_tiles, copies_per_face=1, faces=FACE_SETS[faces])
