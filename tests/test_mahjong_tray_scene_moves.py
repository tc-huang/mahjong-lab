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

"""Run in Isaac Lab's environment: the tray task's config with
TrayVariation's moves (TrayEnvCfg.apply_variation), built without an env."""

import math

import pytest

pytest.importorskip("isaaclab_newton")

from mahjong_lab.runtime import task_cfg
from mahjong_lab.tasks.tray.variation import STILL, TrayVariation

TASK = "Mahjong-Tray7TwosFaces-SO101-v1"


def cfg(variation: TrayVariation, cameras: bool = True):
    return task_cfg(
        TASK,
        num_envs=1,
        physics="newton_mjwarp",
        device="cpu",
        cameras=cameras,
        variation=variation,
    )


def test_still_moves_nothing():
    c = cfg(STILL)

    assert c.events.move_arm is None
    assert c.events.move_tray is None
    assert c.events.move_front_cam is None
    assert c.arm_pose_range is None
    assert c.tray_pose_range is None
    assert c.front_cam_jitter is None
    assert c.tray_spread_m == 0.0


def test_the_arm_moves_by_its_range():
    c = cfg(TrayVariation(arm_shift_m=0.005, arm_turn_rad=math.radians(3)))

    assert c.arm_pose_range["z"] == (-0.005, 0.005)
    assert c.arm_pose_range["yaw"] == pytest.approx((-math.radians(3), math.radians(3)))
    assert c.events.move_arm.params["pose_range"] == c.arm_pose_range
    assert c.events.move_arm.params["asset_cfg"].name == "robot"
    assert c.events.move_tray is None


def test_the_tray_moves_and_widens_its_rooms():
    c = cfg(TrayVariation(tray_shift_m=0.006, tray_turn_rad=math.radians(2)))

    assert c.tray_pose_range["x"] == (-0.006, 0.006)
    assert c.events.move_tray.params["pose_range"] == c.tray_pose_range
    assert c.events.move_tray.params["asset_cfg"].name == "tray"
    assert c.tray_spread_m > 0.006
    assert c.events.move_arm is None


def test_front_cam_moves_and_follows_its_pose():
    c = cfg(TrayVariation(cam_shift_m=0.004, cam_turn_rad=math.radians(1)))

    assert c.front_cam_jitter == (0.004, math.radians(1))
    assert c.events.move_front_cam.params == {
        "shift_m": 0.004,
        "turn_rad": math.radians(1),
    }
    assert c.scene.front_cam.update_latest_camera_pose


def test_front_cam_cannot_move_without_the_cameras():
    with pytest.raises(ValueError, match="without the cameras"):
        cfg(TrayVariation(cam_shift_m=0.004), cameras=False)
