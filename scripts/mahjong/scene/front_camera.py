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

"""front_cam: a Logitech C920 across the pad from the arm, as a camera only.

It faces the arm square, on the pad's center line, its lens 3.9 cm beyond
the pad's far edge. Nearer, the wrist camera mount runs into the real
stand's post, 3.1 cm behind the lens, when the target lies at the middle
of that edge; here it clears the post by 16.5 mm or more, as
scripts/check_camera_stand.py measures it. Its lens is 31 cm above the box floor,
the lowest that keeps the whole pad in frame, within the owner's 35 cm
limit, and it looks down 63 degrees: the frame sees only the box floor,
none of its edges or walls, and its bottom edge shows about 17 px of floor
beyond the pad. The pad's two corners nearest the lens sit
about 5 px inside the frame's sides. A tile's face spans about 18 px across
its short side at pi0's 224 x 224 input; the arm shows only from the wrist
down. Position and aim are offsets from where the shoulder_pan axis meets
the table. The focal length is Logitech's; the vertical field of view is
the real C920's at 640 x 480, calibrated with
scripts/real/calibrate_camera.py (fy 619.4 px). Its distortion and
off-centre principal point are not modelled.
"""

import math

from pxr import Gf, Usd, UsdGeom

from .usd import ROOT

RESOLUTION = (640, 480)
# Isaac Lab's PinholeCameraCfg default. Authored, since a USD camera's own
# default near plane, 1 m, would clip the whole box.
CLIPPING_RANGE = (0.01, 1e6)
FOCAL_LENGTH = 3.67
VERTICAL_FOV_DEG = 42.36
POSITION_FROM_PAN_AXIS = Gf.Vec3d(0.374, 0.0, 0.31)
LOOK_AT_FROM_PAN_AXIS = Gf.Vec3d(0.216, 0.0, 0.0)
# The real stand, as v0's schematic of it: a square base plate on the box
# floor, a square post, and a block under the camera's clip where its tripod
# screw goes. Not in the scene; scripts/check_camera_stand.py keeps the arm off it.
C920 = ROOT / "assets/objects/c920/c920.usda"
STAND_POST = 0.015  # square section of the upright
STAND_BASE = (0.07, 0.006)  # base plate: side, thickness
STAND_BLOCK = 0.02  # cube under the camera


def horizontal_aperture() -> float:
    width, height = RESOLUTION
    return (
        2 * FOCAL_LENGTH * math.tan(math.radians(VERTICAL_FOV_DEG) / 2) * width / height
    )


def look_at(position: Gf.Vec3d, target: Gf.Vec3d) -> Gf.Matrix4d:
    """Camera-to-world matrix looking from position at target, +z up in the
    image; USD cameras look down their -z with +y up."""
    forward = (target - position).GetNormalized()
    right = Gf.Cross(forward, Gf.Vec3d(0, 0, 1)).GetNormalized()
    up = Gf.Cross(right, forward)
    return Gf.Matrix4d(*right, 0, *up, 0, *(-forward), 0, *position, 1)


def pose(pan_axis_xy: tuple[float, float], table_top: float) -> Gf.Matrix4d:
    anchor = Gf.Vec3d(*pan_axis_xy, table_top)
    return look_at(anchor + POSITION_FROM_PAN_AXIS, anchor + LOOK_AT_FROM_PAN_AXIS)


def add_front_camera(stage, path: str, camera_pose: Gf.Matrix4d) -> None:
    width, height = RESOLUTION
    camera = UsdGeom.Camera.Define(stage, path)
    camera.CreateFocalLengthAttr(FOCAL_LENGTH)
    camera.CreateHorizontalApertureAttr(horizontal_aperture())
    camera.CreateVerticalApertureAttr(horizontal_aperture() * height / width)
    camera.CreateClippingRangeAttr(Gf.Vec2f(*CLIPPING_RANGE))
    camera.AddTransformOp().Set(camera_pose)


def c920_geometry() -> tuple[Gf.Vec3d, Gf.Range3d]:
    """The C920 model's tripod thread and bounds, in its own camera frame."""
    # Keep the stage referenced; its prims expire when it is collected.
    stage = Usd.Stage.Open(str(C920))
    prim = stage.GetDefaultPrim()
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    bounds = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    return Gf.Vec3d(*prim.GetCustomDataByKey("webcam")["tripod_mount_m"]), bounds


def stand(camera_pose: Gf.Matrix4d, table_top: float) -> dict:
    """The stand under the camera at camera_pose, as axis-aligned boxes
    (lower and upper corners), and the camera's body as a box along the
    camera's axes (center, half size, and its x, y, z axes as rows), in
    meters in the scene's frame. The post rises to the tripod thread."""
    mount, bounds = c920_geometry()
    x, y, top = camera_pose.Transform(mount)
    block, post = STAND_BLOCK / 2, STAND_POST / 2
    side, thickness = STAND_BASE
    boxes = {
        "block": ((x - block, y - block, top - 2 * block), (x + block, y + block, top)),
        "post": (
            (x - post, y - post, table_top + thickness),
            (x + post, y + post, top - 2 * block),
        ),
        "base": (
            (x - side / 2, y - side / 2, table_top),
            (x + side / 2, y + side / 2, table_top + thickness),
        ),
    }
    return {
        "boxes_m": {name: [list(lo), list(hi)] for name, (lo, hi) in boxes.items()},
        "camera_body_m": {
            "center": list(camera_pose.Transform(bounds.GetMidpoint())),
            "half_size": list(bounds.GetSize() / 2),
            "axes": [list(camera_pose.GetRow3(i).GetNormalized()) for i in range(3)],
        },
    }


def placement_in_box(
    camera_pose: Gf.Matrix4d,
    box_front_x: float,
    left_inner_wall_y: float,
    table_top: float,
) -> dict[str, float]:
    """Where to set the real C920 up, measured from the box's open front
    edge, its left inner wall (the arm's left, +y) and its floor, in meters
    and degrees. Heading 0 looks toward the back wall, 90 toward the left
    wall and -90 toward the right wall."""
    lens = camera_pose.ExtractTranslation()
    forward = camera_pose.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized()
    aim = lens + forward * ((lens[2] - table_top) / -forward[2])
    post = camera_pose.Transform(c920_geometry()[0])
    return {
        "lens_from_front_edge_m": lens[0] - box_front_x,
        "lens_from_left_inner_wall_m": left_inner_wall_y - lens[1],
        "post_center_from_front_edge_m": post[0] - box_front_x,
        "post_center_from_left_inner_wall_m": left_inner_wall_y - post[1],
        "lens_above_floor_m": lens[2] - table_top,
        "aim_on_floor_from_front_edge_m": aim[0] - box_front_x,
        "aim_on_floor_from_left_inner_wall_m": left_inner_wall_y - aim[1],
        "heading_deg": math.degrees(math.atan2(forward[1], forward[0])),
        "tilt_down_deg": math.degrees(
            math.atan2(-forward[2], math.hypot(forward[0], forward[1]))
        ),
    }
