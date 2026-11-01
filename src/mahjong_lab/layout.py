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

"""Where the v1 scene puts everything, as scripts/mahjong/build_scene.py
writes it to layout.json.

Isaac Lab builds its configs before it starts, when pxr cannot be imported,
so the geometry they need comes from this file rather than from the USD.
Positions are in meters in the scene's frame: origin under the center of
the box's base board, +z up, +x from the box's open front toward its back
wall.
"""

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from mahjong_lab.assets import MAHJONG_ASSETS_DIR

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class Pose:
    pos: Vec3
    rot: tuple[float, float, float, float]
    """Quaternion (x, y, z, w), as Isaac Lab's configs take it."""


@dataclass(frozen=True)
class Servo:
    """The STS3215 12 V model fitted in
    assets/robots/so_follower/build_so_follower.py, as the arm's USD
    carries it; README "Servos" there says where each value comes from."""

    kp: float
    """N m/rad, at LeRobot's firmware P 16."""
    damping: float
    """N m s/rad: viscous friction and back-EMF."""
    armature: float
    """kg m^2."""
    forcerange: float
    """N m, the arm joints' torque limit."""
    gripper_torque_fraction: float
    """Of forcerange, on the gripper, as LeRobot limits it."""
    frictionloss: float
    """N m of Coulomb friction."""
    max_velocity: float
    """rad/s, the firmware's limit on how fast its goal moves."""
    command_delay: float
    """s."""


@dataclass(frozen=True)
class Pad:
    center_xy: Vec2
    size_xy: Vec2
    top_z: float


@dataclass(frozen=True)
class Tray:
    """v0's rectangular pocket tray, square to the box; only the tray task
    spawns it."""

    usd: Path
    pose: Pose
    """The center of its underside."""
    size: Vec3
    pocket_size: Vec2
    """Along the tray's x, the pocket's long axis, and y."""
    seated_tile_center_z: float
    """A seated tile's center above the tray's underside."""
    seated_height_tolerance: float
    max_tilt_deg: float


@dataclass(frozen=True)
class Rack:
    """v0's rack lengthened to seven slots, off the pad's -y side and turned
    half a turn, so that a tile leaning on its back wall faces front_cam;
    only the rack tasks spawn it.

    The groove's values are in the rack's own frame, as
    scripts/lightbox/build_rack.py writes them: origin at the center of its
    underside, +x from the front lip toward the back wall, the groove along
    y, the stop at +y."""

    usd: Path
    pose: Pose
    """The center of its underside."""
    size: Vec3
    """Its bounding box, along its own x, y and z."""
    slots: int
    lean_deg: float
    """How far the floor slopes down toward the back wall, which a tile let
    go leans back by."""
    clearance: float
    """Between a tile and each wall, at the floor."""
    groove_width: float
    """Across the groove, along the floor."""
    floor_origin_xz: Vec2
    """The groove's front foot, where the floor meets the lip, in the
    rack's x-z plane."""
    floor_along_xz: Vec2
    """The unit vector down the floor toward the back wall, in x-z."""
    floor_normal_xz: Vec2
    """The floor's unit normal, in x-z."""
    groove_y_range: Vec2
    """From the open end to the stop's face."""
    stop_face_y: float
    lip_height: float
    """Above the floor, along its normal."""
    back_wall_height: float
    """Above the floor, along its normal."""
    stop_height: float
    """Above the underside."""


@dataclass(frozen=True)
class GripperCamera:
    parent_in_arm: str
    """The prim the camera goes under, relative to the arm's root."""
    focal_length: float
    horizontal_aperture: float
    vertical_aperture: float


@dataclass(frozen=True)
class OrientedBox:
    center: Vec3
    half_size: Vec3
    """Along the box's own axes."""
    axes: tuple[Vec3, Vec3, Vec3]
    """The box's x, y and z axes in the scene's frame, as rows."""


@dataclass(frozen=True)
class CameraStand:
    """The real front_cam's stand, which the scene leaves out."""

    boxes: dict[str, tuple[Vec3, Vec3]]
    """Lower and upper corners of each axis-aligned part."""
    camera_body: OrientedBox
    """The C920's body, along the camera's axes."""


@dataclass(frozen=True)
class Cameras:
    resolution: tuple[int, int]
    clipping_range: Vec2
    front_cam_prim: str
    """front_cam's prim, relative to the environment's root."""
    front_cam_stand: CameraStand
    gripper_cam: GripperCamera


@dataclass(frozen=True)
class Layout:
    assets_dir: Path
    env_usd: Path
    arm_usd: Path
    tile_usd_pattern: str
    table_top_z: float
    arm: Pose
    arm_servo: Servo
    fixed_jaw_tip_in_gripper: Vec3
    """The fixed jaw's tip in the gripper body's frame: the lowest vertex,
    along the gripper's -z, of the jaw's printed part."""
    pan_axis_xy: Vec2
    pad: Pad
    tile_size: Vec3
    """Width (x), height (y) and thickness (z); the face is the +z side."""
    tray_zone_x: Vec2
    """Kept free between the arm and the pad, for a tray."""
    tray_zone_y: Vec2
    tray: Tray
    rack: Rack
    parking_slots: tuple[Vec3, ...]
    """Centers of the tiles off the pad, face up on the box's roof."""
    cameras: Cameras

    def tile_usd(self, face_id: str) -> Path:
        return self.assets_dir / self.tile_usd_pattern.format(face=face_id)


@cache
def read_layout(assets_dir: Path = MAHJONG_ASSETS_DIR) -> Layout:
    data = json.loads((assets_dir / "layout.json").read_text())
    cameras = data["cameras"]
    tray = data["tray"]
    rack = data["rack"]
    groove = rack["groove"]
    gripper = cameras["gripper_cam"]
    stand = cameras["front_cam"]["stand"]
    body = stand["camera_body_m"]
    return Layout(
        assets_dir=assets_dir,
        env_usd=assets_dir / data["env_usd"],
        arm_usd=assets_dir / data["arm_usd"],
        tile_usd_pattern=data["tile_usd"],
        table_top_z=data["table_top_z_m"],
        arm=Pose(tuple(data["arm"]["pos"]), tuple(data["arm"]["rot"])),
        arm_servo=Servo(**data["arm_servo"]),
        fixed_jaw_tip_in_gripper=tuple(data["fixed_jaw_tip_in_gripper_m"]),
        pan_axis_xy=tuple(data["pan_axis_xy_m"]),
        pad=Pad(
            center_xy=tuple(data["pad"]["center_xy_m"]),
            size_xy=tuple(data["pad"]["size_xy_m"]),
            top_z=data["pad"]["top_z_m"],
        ),
        tile_size=tuple(data["tile_size_m"]),
        tray_zone_x=tuple(data["tray_zone"]["x_range_m"]),
        tray_zone_y=tuple(data["tray_zone"]["y_range_m"]),
        tray=Tray(
            usd=assets_dir / tray["usd"],
            pose=Pose(tuple(tray["pos"]), tuple(tray["rot"])),
            size=tuple(tray["size_m"]),
            pocket_size=tuple(tray["pocket_size_m"]),
            seated_tile_center_z=tray["seated_tile_center_z_m"],
            seated_height_tolerance=tray["seated_height_tolerance_m"],
            max_tilt_deg=tray["max_tilt_deg"],
        ),
        rack=Rack(
            usd=assets_dir / rack["usd"],
            pose=Pose(tuple(rack["pos"]), tuple(rack["rot"])),
            size=tuple(rack["size_m"]),
            slots=groove["slots"],
            lean_deg=groove["lean_deg"],
            clearance=groove["clearance_m"],
            groove_width=groove["groove_width_m"],
            floor_origin_xz=tuple(groove["floor_origin_xz_m"]),
            floor_along_xz=tuple(groove["floor_along_xz"]),
            floor_normal_xz=tuple(groove["floor_normal_xz"]),
            groove_y_range=tuple(groove["groove_y_range_m"]),
            stop_face_y=groove["stop_face_y_m"],
            lip_height=groove["lip_height_m"],
            back_wall_height=groove["back_wall_height_m"],
            stop_height=groove["stop_height_m"],
        ),
        parking_slots=tuple(tuple(slot) for slot in data["parking_slots_m"]),
        cameras=Cameras(
            resolution=tuple(cameras["resolution"]),
            clipping_range=tuple(cameras["clipping_range"]),
            front_cam_prim=cameras["front_cam"]["prim"],
            front_cam_stand=CameraStand(
                boxes={
                    name: (tuple(lo), tuple(hi))
                    for name, (lo, hi) in stand["boxes_m"].items()
                },
                camera_body=OrientedBox(
                    center=tuple(body["center"]),
                    half_size=tuple(body["half_size"]),
                    axes=(
                        tuple(body["axes"][0]),
                        tuple(body["axes"][1]),
                        tuple(body["axes"][2]),
                    ),
                ),
            ),
            gripper_cam=GripperCamera(
                parent_in_arm=gripper["parent_in_arm"],
                focal_length=gripper["focal_length"],
                horizontal_aperture=gripper["horizontal_aperture"],
                vertical_aperture=gripper["vertical_aperture"],
            ),
        ),
    )


@dataclass(frozen=True)
class Reach:
    """How far the fixed jaw's tip reaches, as
    src/mahjong_lab/scripts/check_reach.py measures it into reach.json."""

    radius_from_pan_axis: float
    """Every point of the pad within this distance of the shoulder_pan axis
    is reachable [m]."""


@cache
def read_reach(assets_dir: Path = MAHJONG_ASSETS_DIR) -> Reach:
    data = json.loads((assets_dir / "reach.json").read_text())
    return Reach(radius_from_pan_axis=data["radius_from_pan_axis_m"])


@dataclass(frozen=True)
class GraspReach:
    """Where the arm grasps a face-up tile top-down at any yaw and lifts it,
    as src/mahjong_lab/scripts/check_grasp.py measures it into grasp.json."""

    radius_from_pan_axis: float
    """Every point of the pad within this distance of the shoulder_pan axis
    is grasped [m]."""
    keep_out_half_size: Vec2
    """Half the size, along the tile's x and y, of the rectangle around a
    grasped tile's center that the arm's colliders below its top fill [m],
    at the farthest grasp."""
    keep_out_by_distance: tuple[tuple[float, float, float], ...]
    """The same, by band of distance from the pan axis: each band's far end
    and half size [m], nearest first."""
    grasp_point_in_gripper: Vec3
    """Where a grasped tile's center is held, in the gripper body's frame."""
    tile_slide: float
    """How far the closing jaws slide the tile along its x, against the
    fixed jaw [m]."""


@cache
def read_grasp(assets_dir: Path = MAHJONG_ASSETS_DIR) -> GraspReach:
    data = json.loads((assets_dir / "grasp.json").read_text())
    return GraspReach(
        radius_from_pan_axis=data["radius_from_pan_axis_m"],
        keep_out_half_size=tuple(data["keep_out_half_size_in_tile_m"]),
        keep_out_by_distance=tuple(
            (far, hx, hy) for far, hx, hy in data["keep_out_by_distance_m"]
        ),
        grasp_point_in_gripper=tuple(data["grasp_point_in_gripper_m"]),
        tile_slide=data["tile_slide_m"],
    )


@dataclass(frozen=True)
class StandSpot:
    """Where the stand task stands a tile up, and the room its motions there
    keep, as src/mahjong_lab/scripts/check_stand_tile.py measures it into
    stand.json."""

    spot_xy: Vec2
    """The standing tile's center, in the scene's frame [m]."""
    keep_out: tuple[Vec2, ...]
    """The outline, in the scene's frame, of what standing a tile up fills
    below the pad's tiles' tops: the tile lying flat and standing, and the
    arm's colliders as it lays it down, tips it up, lets go and leaves,
    grown by a margin [m]."""
    held_center_in_gripper: Vec3
    """Where the stand grasp holds a tile's center, in the gripper body's
    frame [m]."""


@cache
def read_stand(assets_dir: Path = MAHJONG_ASSETS_DIR) -> StandSpot:
    data = json.loads((assets_dir / "stand.json").read_text())
    return StandSpot(
        spot_xy=tuple(data["spot_xy_m"]),
        keep_out=tuple(tuple(p) for p in data["keep_out_m"]),
        held_center_in_gripper=tuple(data["held_center_in_gripper_m"]),
    )


@dataclass(frozen=True)
class RackSpot:
    """How the arm takes a tile standing at the stand spot from above and
    puts it in the rack, and the room its motions there keep, as
    src/mahjong_lab/scripts/check_rack.py measures it into rack.json."""

    held_center_in_gripper: Vec3
    """Where the rack's top grasp holds a tile's center, in the gripper
    body's frame [m]."""
    keep_out: tuple[Vec2, ...]
    """The outline, in the scene's frame, of where a tile let go on its way
    into the rack, or seated in it, is not dropped: the rack's footprint
    grown by a tile's height and a margin, short of the pad [m]."""
    released_rad: float
    """How far the jaws have to be open for a seated tile still between
    them to be let go [rad]: across the tile's 17 mm thickness, as far
    past closed on it as the tray task's 0.12 is across its 22 mm width."""


@cache
def read_rack(assets_dir: Path = MAHJONG_ASSETS_DIR) -> RackSpot:
    data = json.loads((assets_dir / "rack.json").read_text())
    return RackSpot(
        held_center_in_gripper=tuple(data["held_center_in_gripper_m"]),
        keep_out=tuple(tuple(p) for p in data["keep_out_m"]),
        released_rad=data["released_rad"],
    )
