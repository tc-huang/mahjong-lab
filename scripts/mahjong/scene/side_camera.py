"""side_cam: a Logitech C920 beside the pad's left edge, as a camera only.

Its lens is 30 cm above the box floor, within the owner's 35 cm limit,
facing the right wall square and looking down 54 degrees at the pad: as
close as it gets with the pad, a tray and a rack all in frame, where a tile
spans about 46 px. Position and aim are offsets from where the shoulder_pan
axis meets the table. The focal length is Logitech's; the vertical field of
view is the real C920's at 640 x 480, calibrated with
scripts/real/calibrate_camera.py (fy 619.4 px). Its distortion and
off-centre principal point are not modelled.
"""

import math

from pxr import Gf, UsdGeom

RESOLUTION = (640, 480)
# Isaac Lab's PinholeCameraCfg default. Authored, since a USD camera's own
# default near plane, 1 m, would clip the whole box.
CLIPPING_RANGE = (0.01, 1e6)
FOCAL_LENGTH = 3.67
VERTICAL_FOV_DEG = 42.36
POSITION_FROM_PAN_AXIS = Gf.Vec3d(0.22, 0.24, 0.30)
LOOK_AT_FROM_PAN_AXIS = Gf.Vec3d(0.22, 0.02, 0.0)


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


def add_side_camera(stage, path: str, camera_pose: Gf.Matrix4d) -> None:
    width, height = RESOLUTION
    camera = UsdGeom.Camera.Define(stage, path)
    camera.CreateFocalLengthAttr(FOCAL_LENGTH)
    camera.CreateHorizontalApertureAttr(horizontal_aperture())
    camera.CreateVerticalApertureAttr(horizontal_aperture() * height / width)
    camera.CreateClippingRangeAttr(Gf.Vec2f(*CLIPPING_RANGE))
    camera.AddTransformOp().Set(camera_pose)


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
    return {
        "lens_from_front_edge_m": lens[0] - box_front_x,
        "lens_from_left_inner_wall_m": left_inner_wall_y - lens[1],
        "lens_above_floor_m": lens[2] - table_top,
        "aim_on_floor_from_front_edge_m": aim[0] - box_front_x,
        "aim_on_floor_from_left_inner_wall_m": left_inner_wall_y - aim[1],
        "heading_deg": math.degrees(math.atan2(forward[1], forward[0])),
        "tilt_down_deg": math.degrees(
            math.atan2(-forward[2], math.hypot(forward[0], forward[1]))
        ),
    }
