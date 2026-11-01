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

"""Where the tiles not on the pad rest: in rows on the light box's roof.

The roof is opaque and every camera is under it, so none sees them, and the
arm cannot reach them. One slot per tile of the full set lets every face
have all its copies spawned.
"""

SLOTS_PER_SIDE = 12
SPACING = 0.04
CLEARANCE = 0.0001
"""How far above the roof a parked tile starts. Spawned exactly touching
it, a tile can come up overlapping the roof by a rounding error, and
PhysX, as OvPhysX's official build does too, pushes such a tile off at
reset, up to a centimetre; 0.02 mm stops that, 0.1 mm leaves room."""


def slots(
    center_xy: tuple[float, float], roof_top: float, tile_thickness: float
) -> list[tuple[float, float, float]]:
    """Centers of the parked tiles, face up, row by row along y, CLEARANCE
    above the roof."""
    offset = (SLOTS_PER_SIDE - 1) / 2
    z = roof_top + tile_thickness / 2 + CLEARANCE
    return [
        (
            center_xy[0] + (i - offset) * SPACING,
            center_xy[1] + (j - offset) * SPACING,
            z,
        )
        for i in range(SLOTS_PER_SIDE)
        for j in range(SLOTS_PER_SIDE)
    ]
