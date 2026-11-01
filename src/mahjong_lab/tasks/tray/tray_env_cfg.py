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

"""The tray task in Isaac Lab: common.env_cfg's, with the tray, how an
episode is laid out and how it ends. config/<arm>/ adds the actions and the
number of tiles."""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from mahjong_lab.layout import read_layout
from mahjong_lab.tasks.common.env_cfg import TaskEnvCfg
from mahjong_lab.tasks.common.scene_cfg import tray_cfg
from mahjong_lab.tasks.tray import mdp
from mahjong_lab.tasks.tray.spec import tray_spec
from mahjong_lab.tasks.tray.variation import TrayVariation


@configclass
class EventCfg:
    # The arm to its default pose; the tiles, a collection, are lay_out's.
    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    # Isaac Lab's reset_root_state_uniform on the arm's base, set with the
    # env's arm_pose_range (TrayEnvCfg.apply_variation); none keeps it put.
    move_arm: EventTerm | None = None
    # mdp.move_front_cam, set with the env's front_cam_jitter.
    move_front_cam: EventTerm | None = None
    # Isaac Lab's reset_root_state_uniform on the tray, set with the env's
    # tray_pose_range; it moves only a kinematic tray (scene_cfg.tray_cfg).
    move_tray: EventTerm | None = None
    lay_out = EventTerm(func=mdp.lay_out, mode="reset")
    offset_start = EventTerm(func=mdp.offset_start, mode="reset")
    step_physics_once = EventTerm(func=mdp.step_physics_once, mode="startup")


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=mdp.tray_outcome, params={"outcome": "success"})
    pushed = DoneTerm(func=mdp.tray_outcome, params={"outcome": "pushed"})
    dropped = DoneTerm(func=mdp.tray_outcome, params={"outcome": "dropped"})


@configclass
class TrayEnvCfg(TaskEnvCfg):
    target_radius_m: float | None = None
    """How far from the pan axis the target may lie, in place of TraySpec's,
    to lay targets nearer; None keeps the spec's."""
    grasp_spread_m: float = 0.0
    """TraySpec's, for a varying policy's grasps (runtime.task_cfg's
    vary)."""
    arm_pose_range: dict[str, tuple[float, float]] | None = None
    """How far the arm's base may stand off where layout.json puts it, drawn
    per episode by Isaac Lab's reset_root_state_uniform (EventCfg.move_arm),
    as its pose_range: "x", "y", "z" [m], "roll", "pitch", "yaw" [rad]; None
    keeps it there. The pad, its tiles, the tray and front_cam stay."""
    tray_pose_range: dict[str, tuple[float, float]] | None = None
    """How far the tray may stand off where layout.json puts it, drawn per
    episode by Isaac Lab's reset_root_state_uniform (EventCfg.move_tray), as
    its pose_range: "x", "y" [m] and "yaw" [rad], on the box's base board;
    None keeps it there, a static collider."""
    tray_spread_m: float = 0.0
    """TraySpec's, for a moving tray."""
    front_cam_jitter: tuple[float, float] | None = None
    """How far front_cam may stand off where the scene puts it, drawn per
    episode by mdp.move_front_cam (EventCfg.move_front_cam): along each of
    the scene's axes [m] and about each of its own [rad]; None keeps it
    there."""
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.apply_spec(tray_spec(self.num_tiles, self.faces))
        self.scene.tray = tray_cfg()

    def apply_variation(self, v: TrayVariation) -> None:
        """Move the arm's base, the tray and front_cam per episode as v
        says: each one's range, its reset event, and what else its move
        needs."""
        if v.arm_shift_m or v.arm_turn_rad:
            self.arm_pose_range = {
                **{axis: (-v.arm_shift_m, v.arm_shift_m) for axis in ("x", "y", "z")},
                "yaw": (-v.arm_turn_rad, v.arm_turn_rad),
            }
            self.events.move_arm = EventTerm(
                func=mdp.reset_root_state_uniform,
                mode="reset",
                params={
                    "pose_range": self.arm_pose_range,
                    "velocity_range": {},
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            )
        if v.tray_shift_m or v.tray_turn_rad:
            self.scene.tray = tray_cfg(movable=True)
            self.tray_pose_range = {
                "x": (-v.tray_shift_m, v.tray_shift_m),
                "y": (-v.tray_shift_m, v.tray_shift_m),
                "yaw": (-v.tray_turn_rad, v.tray_turn_rad),
            }
            # Turned by t, the footprint's half size along x grows by at most
            # sy / 2 sin t, along y sx / 2 sin t.
            sx, sy, _ = read_layout().tray.size
            self.tray_spread_m = v.tray_shift_m + max(sx, sy) / 2 * math.sin(
                v.tray_turn_rad
            )
            self.events.move_tray = EventTerm(
                func=mdp.reset_root_state_uniform,
                mode="reset",
                params={
                    "pose_range": self.tray_pose_range,
                    "velocity_range": {},
                    "asset_cfg": SceneEntityCfg("tray"),
                },
            )
        if v.moves_front_cam:
            if self.scene.front_cam is None:
                raise ValueError("front_cam cannot move without the cameras")
            self.front_cam_jitter = (v.cam_shift_m, v.cam_turn_rad)
            self.events.move_front_cam = EventTerm(
                func=mdp.move_front_cam,
                mode="reset",
                params={"shift_m": v.cam_shift_m, "turn_rad": v.cam_turn_rad},
            )
            # Newton's renderer otherwise keeps rendering from where it started.
            self.scene.front_cam = self.scene.front_cam.replace(
                update_latest_camera_pose=True
            )
