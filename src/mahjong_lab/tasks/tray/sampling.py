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

"""How a tray episode lays its tiles out: as a reach episode, with room
kept around the tiles for the open jaws. The target lies where the arm
grasps it at any yaw (grasp.json), within the spec's target radius. Around
a tile, the rectangle that holds both the arm's colliders below its top as
it is grasped, sized by its distance from the pan axis, and the tile itself
as the closing jaws slide it along its x, either way, grown by the spec's
margin, stays clear of the other tiles and the tray: on PhysX, with the
tiles allowed to touch, the sliding target dragged a decoy touching its end
past the push threshold in 3 of 128 episodes. Every tile keeps that room,
unless the spec says otherwise, so the room does not tell the target."""

import numpy as np
from shapely.geometry import Polygon

from mahjong_lab.layout import GraspReach, Layout, Reach
from mahjong_lab.tasks.common.sampling import (
    Clearance,
    Sampler,
    grasp_radius,
    grasp_rooms,
    rectangle,
)
from mahjong_lab.tasks.tray.spec import TraySpec


def tray_outline(layout: Layout, spread: float = 0.0) -> Polygon:
    """The tray's footprint in the scene's frame, grown by spread on every
    side; it is square to the box."""
    x, y, _ = layout.tray.pose.pos
    sx, sy, _ = layout.tray.size
    half = np.array([sx / 2 + spread, sy / 2 + spread])
    return Polygon(rectangle(half, np.array([x, y]), 0.0))


def rooms(
    spec: TraySpec, layout: Layout, grasp: GraspReach
) -> tuple[tuple[float, float, float], ...]:
    """The room kept around a tile, grown by the spec's grasp spread."""
    return grasp_rooms(layout, grasp, spec.keep_out_margin_m, spec.grasp_spread_m)


def target_radius(spec: TraySpec, grasp: GraspReach) -> float:
    """The most the target's corners lie from the pan axis."""
    return grasp_radius(grasp, spec.target_radius_m)


def sampler(spec: TraySpec, layout: Layout, reach: Reach, grasp: GraspReach) -> Sampler:
    return Sampler(
        spec,
        layout,
        reach,
        clearance=Clearance(
            radius=target_radius(spec, grasp),
            rooms=rooms(spec, layout, grasp),
            fixed=(tray_outline(layout, spec.tray_spread_m),),
            every_tile=spec.room_around_every_tile,
        ),
    )
