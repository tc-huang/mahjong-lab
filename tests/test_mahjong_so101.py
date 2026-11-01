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

"""Run in Isaac Lab's environment."""

from pathlib import Path

import pytest

pytest.importorskip("isaaclab")

from isaaclab_tasks.utils.hydra import resolve_presets

from mahjong_lab.assets import SO101_JOINTS
from mahjong_lab.assets.so101 import SO101_CFG
from mahjong_lab.layout import read_layout


def test_it_spawns_v1s_arm_wrapper():
    assert Path(SO101_CFG.spawn.usd_path).name == "so101.usda"
    assert Path(SO101_CFG.spawn.usd_path).is_file()


def test_its_drives_cover_every_joint_once():
    driven = [j for a in SO101_CFG.actuators.values() for j in a.joint_names_expr]

    assert sorted(driven) == sorted(SO101_JOINTS)


@pytest.mark.parametrize(
    ("physics", "drives_damp"),
    [("isaacsim_physx", True), ("newton_mjwarp", False), ("ovphysx", False)],
)
def test_its_drives_take_the_servo_model_from_the_layout(physics, drives_damp):
    servo = read_layout().arm_servo
    cfg = resolve_presets(SO101_CFG.copy(), (physics,))
    arm, gripper = cfg.actuators["servos"], cfg.actuators["gripper"]

    for drive in (arm, gripper):
        assert (drive.stiffness, drive.damping, drive.armature) == (
            servo.kp,
            servo.damping if drives_damp else 0.0,
            servo.armature,
        )
    assert arm.joint_effort_limit == servo.forcerange
    assert gripper.joint_effort_limit == pytest.approx(
        servo.forcerange * servo.gripper_torque_fraction
    )
