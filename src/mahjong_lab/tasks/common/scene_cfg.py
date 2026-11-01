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

"""The v1 scene in Isaac Lab, and the physics it runs on.

Every environment holds the light box with the pad and front_cam, the arm
with gripper_cam, and copies_per_face tiles of every face, parked face up
on the box's roof until an episode lays some of them out.

Where each value comes from: src/mahjong_lab/docs/design.md, "Parameter sources".
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import (
    ArticulationCfg,
    AssetBaseCfg,
    RigidObjectCfg,
    RigidObjectCollectionCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_tasks.utils import PresetCfg
from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from mahjong_lab.assets.so101 import SO101_CFG
from mahjong_lab.faces import faces
from mahjong_lab.layout import read_layout

PHYSICS_HZ = 210
"""The least multiple of LeRobot's 30 fps not below the 200 Hz the arm's
upstream model (newton-assets robotstudio_so101) is tuned at."""
ENV_SPACING = 1.0
"""The box's 0.90 m long side rounded up; environments do not collide with
each other, so this only spaces them out to look at."""


@configclass
class PhysicsCfg(PresetCfg):
    """physics=isaacsim_physx, the default, physics=newton_mjwarp, or
    physics=ovphysx, PhysX without Kit."""

    isaacsim_physx = PhysxCfg()
    # The solver takes PhysX's USD defaults on the PhysicsScene, which no
    # USD here authors; the GPU buffers are PhysxCfg's defaults.
    ovphysx = OvPhysxCfg()
    newton_mjwarp = NewtonCfg(
        # cone, impratio and integrator: the arm's upstream model's own.
        # njmax and nconmax: the peaks of a MAX_TILES episode, about 402
        # contacts per environment and, since the tiles' torsional friction
        # (scripts/mahjong/scene/tiles.py CONTACT_CONDIM) added a row to each
        # of their contacts, 1,495 constraint rows, up from 1,122; rows with
        # about a fifth to spare, contacts rounded up.
        solver_cfg=MJWarpSolverCfg(
            cone="elliptic",
            impratio=10.0,
            integrator="implicitfast",
            njmax=1800,
            nconmax=500,
        ),
    )
    default = isaacsim_physx


def tile_names(copies_per_face: int) -> list[str]:
    """The tiles spawned, "<face>_<copy>", in the order they park."""
    return [
        f"{f.id}_{copy}"
        for f in faces()
        for copy in range(min(f.count, copies_per_face))
    ]


def tiles_cfg(copies_per_face: int) -> RigidObjectCollectionCfg:
    """copies_per_face tiles of every face, at most a full set's count of
    it, each in its own parking slot."""
    layout = read_layout()
    names = tile_names(copies_per_face)
    assert len(names) <= len(layout.parking_slots), len(names)
    return RigidObjectCollectionCfg(
        rigid_objects={
            name: RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Tile_{name}",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(layout.tile_usd(name.rsplit("_", 1)[0]))
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=slot),
            )
            for name, slot in zip(names, layout.parking_slots)
        }
    )


def tray_cfg(movable: bool = False) -> AssetBaseCfg:
    """The tray where layout.json puts it: a static collider, or if movable
    a kinematic rigid body (tray_kinematic.usda) that events can move."""
    tray = read_layout().tray
    if movable:
        return RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Tray",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(tray.usd.with_name("tray_kinematic.usda"))
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=tray.pose.pos, rot=tray.pose.rot
            ),
        )
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Tray",
        spawn=sim_utils.UsdFileCfg(usd_path=str(tray.usd)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=tray.pose.pos, rot=tray.pose.rot),
    )


def rack_cfg() -> AssetBaseCfg:
    """The rack where layout.json puts it, a static collider."""
    rack = read_layout().rack
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Rack",
        spawn=sim_utils.UsdFileCfg(usd_path=str(rack.usd)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=rack.pose.pos, rot=rack.pose.rot),
    )


def _camera(prim_path: str, spawn: sim_utils.PinholeCameraCfg | None) -> CameraCfg:
    width, height = read_layout().cameras.resolution
    return CameraCfg(
        prim_path=prim_path,
        spawn=spawn,
        # The lens' frame is a USD camera's: -z ahead, +y up.
        offset=CameraCfg.OffsetCfg(convention="opengl"),
        width=width,
        height=height,
        renderer_cfg=MultiBackendRendererCfg(),
    )


def _gripper_cam() -> CameraCfg:
    cameras = read_layout().cameras
    lens = cameras.gripper_cam
    return _camera(
        f"{{ENV_REGEX_NS}}/Robot/{lens.parent_in_arm}/gripper_cam",
        sim_utils.PinholeCameraCfg(
            focal_length=lens.focal_length,
            horizontal_aperture=lens.horizontal_aperture,
            vertical_aperture=lens.vertical_aperture,
            clipping_range=cameras.clipping_range,
        ),
    ).replace(
        # It rides the arm; without this, Newton's renderer keeps rendering
        # from where it started.
        update_latest_camera_pose=True
    )


@configclass
class MahjongSceneCfg(InteractiveSceneCfg):
    """The scene without its tiles, which a task sets with tiles_cfg, or a
    tray or the rack, which a task that needs one sets with tray_cfg or
    rack_cfg."""

    env_spacing: float = ENV_SPACING
    env = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Env",
        spawn=sim_utils.UsdFileCfg(usd_path=str(read_layout().env_usd)),
    )
    robot: ArticulationCfg = SO101_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=SO101_CFG.init_state.replace(
            pos=read_layout().arm.pos, rot=read_layout().arm.rot
        ),
    )
    front_cam = _camera(
        f"{{ENV_REGEX_NS}}/{read_layout().cameras.front_cam_prim}", spawn=None
    )
    gripper_cam = _gripper_cam()
    tiles: RigidObjectCollectionCfg | None = None
    tray: AssetBaseCfg | None = None
    rack: AssetBaseCfg | None = None
