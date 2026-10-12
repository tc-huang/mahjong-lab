"""How a stand episode lays its tiles out: as a tray episode, with the
stand spot's room (stand.json) in place of the tray's outline, which the
tiles and the room around each stay clear of.

The scripted policy grasps the target with the jaws closing along the
tile's +x, which keeps the wrist camera's side along the top of the glyph,
as v0's stand_tile did; the wrist cannot roll that far where the tile's +x
points back at the arm. Until the policy turns such a tile over first, as
v0's did, a target laid that way is turned a half turn: a tile is a
rectangle, so its outline and the room around it stay where they were,
and the stream draws nothing more.
"""

import math
from dataclasses import replace

import numpy as np
from shapely.geometry import Polygon

from env.mahjong.layout import GraspReach, Layout, Reach, StandSpot
from env.mahjong.tasks.reach.sampling import Clearance, Episode, Sampler
from env.mahjong.tasks.stand.spec import StandSpec


def rooms(
    spec: StandSpec, layout: Layout, grasp: GraspReach
) -> tuple[tuple[float, float, float], ...]:
    """The room kept around a tile by band of distance from the pan axis, as
    the tray task's: each band's far end and the half size along the tile's
    x and y, the tile's slide and the margin included. The stand grasp holds
    the tile 5 mm deeper and 7 mm off its center along y, which the
    rectangle's half height, the tile's own plus the margin, still covers."""
    width, height, _ = layout.tile_size
    return tuple(
        (
            far,
            max(jaws_x, width / 2 + grasp.tile_slide) + spec.keep_out_margin_m,
            max(jaws_y, height / 2) + spec.keep_out_margin_m,
        )
        for far, jaws_x, jaws_y in grasp.keep_out_by_distance
    )


def target_radius(spec: StandSpec, grasp: GraspReach) -> float:
    """The most the target's corners lie from the pan axis."""
    return min(grasp.radius_from_pan_axis, spec.target_radius_m)


class StandSampler(Sampler):
    """The tray task's laying out, the target turned a half turn where its
    +x would point back at the pan axis."""

    def sample(self, rng: np.random.Generator) -> Episode:
        episode = super().sample(rng)
        target = episode.target
        out = math.atan2(target.xy[1] - self.pan[1], target.xy[0] - self.pan[0])
        if math.cos(target.yaw - out) >= 0.0:
            return episode
        yaw = math.remainder(target.yaw + math.pi, 2 * math.pi)
        return Episode((replace(target, yaw=yaw), *episode.tiles[1:]))


def sampler(
    spec: StandSpec, layout: Layout, reach: Reach, grasp: GraspReach, stand: StandSpot
) -> StandSampler:
    return StandSampler(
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
