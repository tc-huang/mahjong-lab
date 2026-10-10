"""How a tray episode lays its tiles out: as a reach episode, with room
kept around the target for the open jaws. The target lies where the arm
grasps it at any yaw (grasp.json), within the spec's target radius. Around it, the rectangle that holds both
the arm's colliders below its top as it is grasped and the target itself as
the closing jaws slide it along its x, either way, grown by the spec's
margin, stays clear of the other tiles and the tray: on PhysX, with the
tiles allowed to touch, the sliding target dragged a decoy touching its end
past the push threshold in 3 of 128 episodes."""

import numpy as np
from shapely.geometry import Polygon

from env.mahjong.layout import GraspReach, Layout, Reach
from env.mahjong.tasks.reach.sampling import Clearance, Sampler, rectangle
from env.mahjong.tasks.tray.spec import TraySpec


def tray_outline(layout: Layout) -> Polygon:
    """The tray's footprint in the scene's frame; it is square to the box."""
    x, y, _ = layout.tray.pose.pos
    sx, sy, _ = layout.tray.size
    return Polygon(rectangle(np.array([sx / 2, sy / 2]), np.array([x, y]), 0.0))


def kept_half_size(
    spec: TraySpec, layout: Layout, grasp: GraspReach
) -> tuple[float, float]:
    """Half the size, along the target's x and y, of the room kept around
    it, the margin included."""
    width, height, _ = layout.tile_size
    jaws_x, jaws_y = grasp.keep_out_half_size
    return (
        max(jaws_x, width / 2 + grasp.tile_slide) + spec.keep_out_margin_m,
        max(jaws_y, height / 2) + spec.keep_out_margin_m,
    )


def sampler(spec: TraySpec, layout: Layout, reach: Reach, grasp: GraspReach) -> Sampler:
    half = kept_half_size(spec, layout, grasp)
    return Sampler(
        spec,
        layout,
        reach,
        clearance=Clearance(
            radius=min(grasp.radius_from_pan_axis, spec.target_radius_m),
            half_size=(half[0], half[1]),
            fixed=(tray_outline(layout),),
        ),
    )
