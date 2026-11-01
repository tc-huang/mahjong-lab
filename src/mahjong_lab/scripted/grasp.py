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

"""Where a grasp holds a tile, in the gripper's frame, adapted from v0's
pick_place (archive/v0/src/env/lightbox/newton/pick_place.py), and what
keeps a grasp clear of the scene.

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

from mahjong_lab.layout import Layout
from mahjong_lab.scripted.kinematics import (
    ArmKinematics,
    body_index,
    collider_points,
    in_world,
)

TILE_OFF_FIXED_JAW = 0.004
"""v0's: the tile's near side from the fixed jaw's inner face, as the jaws
open around it."""
TILE_OFF_FIXED_JAW_RANGE = (0.005, 0.010)
"""Of a varying policy, the same drawn per pick. At 4 mm every grasp held
the tile alike and left the fixed jaw a margin the real arm's placement
missed by: turned 2.45 degrees on the pan axis, about 13 mm at the pad's
middle, and 3.5 mm off, its fixed jaw came down on the tiles' tops
(experiments/mahjong/v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md).
The open jaws, about 41 mm apart, leave the moving one 9 to 14 mm."""
VARY_SPREAD_M = TILE_OFF_FIXED_JAW_RANGE[1] - TILE_OFF_FIXED_JAW
"""How much farther from the fixed jaw a varying policy's grasp may leave
a tile than grasp.json's: the room a varying policy's tiles keep, the
specs' grasp_spread_m."""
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
POCKET_RELEASE = 0.13
"""v0's [rad]: how far the jaws open in the pocket. 0.10 left the tile, turned
in the pocket's clearance, wedged between the fingertips, which carried it
out; 0.12 and 0.14 both let go; past about 0.15 the moving jaw would reach
the finger relief's back wall."""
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
scripts/check_camera_stand.py's threshold."""


@dataclass(frozen=True)
class Grasp:
    point: np.ndarray
    """(3,): the tile's center in the gripper's frame, grasped as planned."""
    fixed_jaw_inner_x: float
    """The fixed jaw's inner face, along the gripper's x."""


def grasp(
    layout: Layout, kinematics: ArmKinematics, off_fixed_jaw: float = TILE_OFF_FIXED_JAW
) -> Grasp:
    """The grasp of a face-up tile on the arm's own colliders, its near side
    off_fixed_jaw from the fixed jaw's inner face, which is the largest x of
    the gripper body's colliders within JAW_BAND above the tip."""
    points, _ = collider_points(kinematics.model, kinematics.gripper)
    tip = kinematics.tip
    finger = points[points[:, 2] <= tip[2] + JAW_BAND]
    inner_x = float(finger[:, 0].max())
    width, _, thickness = layout.tile_size
    return Grasp(
        point=np.array(
            [
                inner_x + off_fixed_jaw + width / 2,
                0.0,
                tip[2] + thickness / 2 - FINGERTIPS_ABOVE_BOTTOM,
            ]
        ),
        fixed_jaw_inner_x=inner_x,
    )


class Clear:
    """Whether arm poses keep clear of the scene: no collider of the
    gripper, its camera mount or the moving jaw (kinematics.BELOW_TIP)
    below the pad, the wrist camera's mount above the tiles' tops,
    no collider of the arm near the front_cam stand.

    The scene is where layout.json puts it around the arm; with the arm's
    base moved, set_frame gives its pose, as a turn about +z and a shift
    from where layout.json puts it, and the poses' points are taken there
    before they are checked."""

    def __init__(self, layout: Layout, kinematics: ArmKinematics):
        self.kinematics = kinematics
        self.turn = np.eye(3)
        self.shift = np.zeros(3)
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

    def set_frame(self, turn: np.ndarray, shift: np.ndarray) -> None:
        """The arm's base turned by turn, (3, 3) about +z, and shifted by
        shift, (3,), from where layout.json puts it."""
        self.turn, self.shift = turn, shift

    def __call__(self, q: np.ndarray) -> np.ndarray:
        """(n,) for poses q, (n, joints), n at most the kinematics' batch."""
        _, lowest = self.kinematics.forward(q)
        lowest = lowest + self.shift[2]
        body_q = self.kinematics.body_poses(q)
        points, radii = self.camera_points
        camera = (
            in_world(body_q, self.camera, points)[..., 2] + self.shift[2] - radii
        ).min(-1)
        ok = (lowest >= self.pad_top - 1e-4) & (
            camera >= self.tiles_top + CAMERA_ABOVE_TILES
        )
        for body, points, _ in self.bodies:
            if not len(points):
                continue
            world = in_world(body_q, body, points) @ self.turn.T + self.shift
            for lo, hi in self.stand:
                ok &= ~np.all((world >= lo) & (world <= hi), axis=-1).any(-1)
        return ok
