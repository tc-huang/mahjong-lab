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

"""How a Rack episode starts: laid out as a stand episode (stand.sampling),
then the target stood on its end at the stand spot, glyph toward the arm,
off the spot and turned by up to what a top grasp was verified for. The
offsets come from the episode's own stream, apart from the layout's, so a
StandRack and a Rack episode of the same seed lay the decoys alike.
"""

from dataclasses import dataclass

import numpy as np

from mahjong_lab.layout import Layout, Vec2, Vec3
from mahjong_lab.tasks.rack.spec import RackSpec

STANDING_STREAM = 3
"""The spawn key of the standing target's offsets within an episode's
SeedSequence; the scripted policy's is 1 and the arm's start's 2."""


@dataclass(frozen=True)
class Standing:
    center: Vec3
    """The tile's center in the scene's frame [m]."""
    heading: float
    """The direction its face points, about +z from the scene's +x [rad]."""

    def rotation(self) -> np.ndarray:
        """(3, 3): the glyph's up vertical, the face along heading."""
        c, s = np.cos(self.heading), np.sin(self.heading)
        face = np.array([c, s, 0.0])
        up = np.array([0.0, 0.0, 1.0])
        return np.column_stack([np.cross(up, face), up, face])


def standing_rng(seed: int, env_index: int, episode_index: int) -> np.random.Generator:
    """The standing target's own stream for an episode."""
    sequence = np.random.SeedSequence(
        [seed, env_index, episode_index], spawn_key=(STANDING_STREAM,)
    )
    return np.random.default_rng(sequence)


def standing_start(
    spec: RackSpec, layout: Layout, spot_xy: Vec2, rng: np.random.Generator
) -> Standing:
    """Where the target starts, standing at spot_xy: its center off the spot
    by up to start_offset_m along x and y, on its end on the box's base
    board, its face turned from the pan axis by up to start_yaw_deg."""
    offset = rng.uniform(-spec.start_offset_m, spec.start_offset_m, size=2)
    turn = np.radians(rng.uniform(-spec.start_yaw_deg, spec.start_yaw_deg))
    xy = np.array(spot_xy) + offset
    to_arm = np.array(layout.pan_axis_xy) - xy
    heading = float(np.arctan2(to_arm[1], to_arm[0]) + turn)
    z = layout.table_top_z + layout.tile_size[1] / 2
    return Standing((float(xy[0]), float(xy[1]), z), heading)
