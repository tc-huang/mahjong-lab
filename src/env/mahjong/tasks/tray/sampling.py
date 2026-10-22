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

from env.mahjong.layout import GraspReach, Layout, Reach
from env.mahjong.tasks.common.sampling import Clearance, Sampler, rectangle
from env.mahjong.tasks.tray.spec import TraySpec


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
    """The room kept around a tile by band of distance from the pan axis:
    each band's far end and the half size along the tile's x and y, the
    tile's slide and the margin included."""
    width, height, _ = layout.tile_size
    return tuple(
        (
            far,
            max(
                jaws_x + spec.grasp_spread_m,
                width / 2 + grasp.tile_slide + spec.grasp_spread_m,
            )
            + spec.keep_out_margin_m,
            max(jaws_y, height / 2) + spec.keep_out_margin_m,
        )
        for far, jaws_x, jaws_y in grasp.keep_out_by_distance
    )


def target_radius(spec: TraySpec, grasp: GraspReach) -> float:
    """The most the target's corners lie from the pan axis."""
    if spec.target_radius_m is None:
        return grasp.radius_from_pan_axis
    return min(grasp.radius_from_pan_axis, spec.target_radius_m)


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
