"""How a stand episode lays its tiles out: as a tray episode, with the
stand spot's room (stand.json) in place of the tray's outline, which the
tiles and the room around each stay clear of. The target lies anywhere the
arm grasps it, at any yaw: the scripted policy sets a tile it cannot take
in the stand grasp down beside the spot and takes it there again.
"""

from shapely.geometry import Polygon

from env.mahjong.layout import GraspReach, Layout, Reach, StandSpot
from env.mahjong.tasks.reach.sampling import Clearance, Sampler
from env.mahjong.tasks.stand.spec import StandSpec


def rooms(
    spec: StandSpec, layout: Layout, grasp: GraspReach
) -> tuple[tuple[float, float, float], ...]:
    """The room kept around a tile by band of distance from the pan axis, as
    the tray task's: each band's far end and the half size along the tile's
    x and y, the tile's slide, a varying grasp's spread and the margin
    included. The stand grasp holds the tile 5 mm deeper and 7 mm off its
    center along y, which the rectangle's half height, the tile's own plus
    the margin, still covers."""
    width, height, _ = layout.tile_size
    spread = spec.grasp_spread_m
    return tuple(
        (
            far,
            max(jaws_x + spread, width / 2 + grasp.tile_slide + spread)
            + spec.keep_out_margin_m,
            max(jaws_y, height / 2) + spec.keep_out_margin_m,
        )
        for far, jaws_x, jaws_y in grasp.keep_out_by_distance
    )


def target_radius(spec: StandSpec, grasp: GraspReach) -> float:
    """The most the target's corners lie from the pan axis."""
    if spec.target_radius_m is None:
        return grasp.radius_from_pan_axis
    return min(grasp.radius_from_pan_axis, spec.target_radius_m)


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
