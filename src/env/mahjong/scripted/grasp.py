"""Where a top-down grasp holds a tile, in the gripper's frame, adapted from
v0's pick_place (src/env/lightbox/newton/pick_place.py).

The fingers point along the gripper's -z and the moving jaw closes along
its -x toward the fixed jaw. The jaws close across the tile's 22 mm width,
its x, and leave the tile this far from the fixed jaw's inner face, so that
closing pushes it against that face; they hold it high enough for the
fingertips to clear the tray's finger-relief ledges.
"""

from dataclasses import dataclass

import numpy as np

from env.mahjong.layout import Layout
from env.mahjong.scripted.kinematics import ArmKinematics, collider_points

TILE_OFF_FIXED_JAW = 0.004
"""v0's: the tile's near side from the fixed jaw's inner face, as the jaws
open around it."""
FINGERTIPS_ABOVE_BOTTOM = 0.0074
"""v0's: 2.4 mm, raised 5 mm (POCKET_GRASP_RAISE) because the tray's finger
reliefs stop at a ledge 4 mm above the pocket floor; grasped lower, the jaws
came down on the ledges and held the tile above the floor."""
JAW_BAND = 0.02
"""How far above the fixed jaw's tip its inner face is looked for: the
fingers' straight part, below where the jaw widens toward the wrist."""
GRIPPER_OPEN = 0.35
"""v0's [rad]: the jaw tips about 45 mm apart."""
GRIPPER_CLOSED = -0.17
"""v0's [rad]: just inside the joint's -10 degree limit, so the servo
squeezes the tile at its force limit."""
PICK_HOVER = 0.04
"""v0's: how far above where it is grasped the tile is lifted to, and the
grasp approached from."""
PLACE_HOVER = 0.025
"""v0's: how far above where it sits seated a tile is lowered from."""


@dataclass(frozen=True)
class Grasp:
    point: np.ndarray
    """(3,): the tile's center in the gripper's frame, grasped as planned."""
    fixed_jaw_inner_x: float
    """The fixed jaw's inner face, along the gripper's x."""


def grasp(layout: Layout, kinematics: ArmKinematics) -> Grasp:
    """The grasp of a face-up tile on the arm's own colliders: the fixed
    jaw's inner face is the largest x of the gripper body's colliders
    within JAW_BAND above the tip."""
    points, _ = collider_points(kinematics.model, kinematics.gripper)
    tip = kinematics.tip
    finger = points[points[:, 2] <= tip[2] + JAW_BAND]
    inner_x = float(finger[:, 0].max())
    width, _, thickness = layout.tile_size
    return Grasp(
        point=np.array(
            [
                inner_x + TILE_OFF_FIXED_JAW + width / 2,
                0.0,
                tip[2] + thickness / 2 - FINGERTIPS_ABOVE_BOTTOM,
            ]
        ),
        fixed_jaw_inner_x=inner_x,
    )
