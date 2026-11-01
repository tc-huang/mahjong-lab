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

"""How a stand episode lays its tiles out: as a tray episode, with the
stand spot's room (stand.json) in place of the tray's outline, which the
tiles and the room around each stay clear of. The target lies anywhere the
arm grasps it, at any yaw: the scripted policy sets a tile it cannot take
in the stand grasp down beside the spot and takes it there again.
"""

from shapely.geometry import Polygon

from mahjong_lab.layout import GraspReach, Layout, Reach, StandSpot
from mahjong_lab.tasks.common.sampling import (
    Clearance,
    Sampler,
    grasp_radius,
    grasp_rooms,
)
from mahjong_lab.tasks.stand.spec import StandSpec


def rooms(
    spec: StandSpec, layout: Layout, grasp: GraspReach
) -> tuple[tuple[float, float, float], ...]:
    """The room kept around a tile, as the tray task's, a varying grasp's
    spread included. The stand grasp holds the tile 5 mm deeper and 7 mm off
    its center along y, which the rectangle's half height, the tile's own
    plus the margin, still covers."""
    return grasp_rooms(layout, grasp, spec.keep_out_margin_m, spec.grasp_spread_m)


def target_radius(spec: StandSpec, grasp: GraspReach) -> float:
    """The most the target's corners lie from the pan axis."""
    return grasp_radius(grasp, spec.target_radius_m)


def sampler(
    spec: StandSpec, layout: Layout, reach: Reach, grasp: GraspReach, stand: StandSpot
) -> Sampler:
    return Sampler(
        spec,
        layout,
        reach,
        clearance=Clearance(
            radius=target_radius(spec, grasp),
            rooms=rooms(spec, layout, grasp),
            fixed=(Polygon(stand.keep_out),),
            every_tile=spec.room_around_every_tile,
        ),
    )
