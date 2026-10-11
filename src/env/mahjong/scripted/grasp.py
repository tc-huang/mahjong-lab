"""Where a grasp holds a tile, in the gripper's frame, adapted from v0's
pick_place (src/env/lightbox/newton/pick_place.py), and what keeps a grasp
clear of the scene.

The fingers point along the gripper's -z and the moving jaw closes along
its -x toward the fixed jaw. The jaws close across the tile's 22 mm width,
its x, and leave the tile this far from the fixed jaw's inner face, so that
closing pushes it against that face; they hold it high enough for the
fingertips to clear the tray's finger-relief ledges.

Near the arm the fingers point straight down. Farther out than that
reaches, they lean outward, by the least of TILTS that grasps the tile, the
wrist camera up where it can be, else the other way round as long as Clear
passes: on the arm's own model, the camera turned down came within 5 mm of
the tiles' tops from about 30 degrees of lean. On Newton, grasped
with the least lean, every tile from 0.27 to 0.34 m held through the lift
and a carry, at any yaw.
"""

from dataclasses import dataclass

import numpy as np

from env.mahjong.layout import Layout
from env.mahjong.scripted.kinematics import (
    ArmKinematics,
    body_index,
    collider_points,
    in_world,
)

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
TILTS = np.radians(np.arange(0, 31, 3))
"""The fingers' leans from straight down tried, least first: every 3
degrees, the step the probe found the least lean with, to 30, past the 24
the pad's far corners took."""
CAMERA_ABOVE_TILES = 0.005
"""How far above the tiles' tops the wrist camera's mount stays, as the
keep-out margin."""
STAND_MARGIN = 0.01
"""How far from the real front_cam stand's boxes every collider stays, as
tools/check_stand.py's threshold."""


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


class Clear:
    """Whether arm poses keep clear of the scene: no collider of the
    gripper below the pad, the wrist camera's mount above the tiles' tops,
    no collider of the arm near the front_cam stand."""

    def __init__(self, layout: Layout, kinematics: ArmKinematics):
        self.kinematics = kinematics
        arm = np.array(layout.arm.pos)
        self.pad_top = layout.pad.top_z - arm[2]
        self.tiles_top = self.pad_top + layout.tile_size[2]
        self.camera = body_index(kinematics.model, "camera_mount")
        self.camera_points = collider_points(kinematics.model, self.camera)
        self.bodies = [
            (b, *collider_points(kinematics.model, b))
            for b in range(kinematics.model.body_count)
        ]
        self.stand = [
            (np.array(lo) - arm - STAND_MARGIN, np.array(hi) - arm + STAND_MARGIN)
            for lo, hi in layout.cameras.front_cam_stand.boxes.values()
        ]

    def __call__(self, q: np.ndarray) -> np.ndarray:
        """(n,) for poses q, (n, joints), n at most the kinematics' batch."""
        _, lowest = self.kinematics.forward(q)
        body_q = self.kinematics.body_poses(q)
        points, radii = self.camera_points
        camera = (in_world(body_q, self.camera, points)[..., 2] - radii).min(-1)
        ok = (lowest >= self.pad_top - 1e-4) & (
            camera >= self.tiles_top + CAMERA_ABOVE_TILES
        )
        for body, points, _ in self.bodies:
            if not len(points):
                continue
            world = in_world(body_q, body, points)
            for lo, hi in self.stand:
                ok &= ~np.all((world >= lo) & (world <= hi), axis=-1).any(-1)
        return ok
