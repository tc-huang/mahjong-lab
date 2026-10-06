"""Run in Isaac Lab's environment."""

from pathlib import Path

import pytest

pytest.importorskip("isaaclab")

from env.mahjong.assets import SO101_JOINTS
from env.mahjong.assets.so101 import SO101_CFG
from env.mahjong.layout import read_layout


def test_it_spawns_v1s_arm_wrapper():
    assert Path(SO101_CFG.spawn.usd_path).name == "so101.usda"
    assert Path(SO101_CFG.spawn.usd_path).is_file()


def test_its_drives_cover_every_joint_once():
    driven = [j for a in SO101_CFG.actuators.values() for j in a.joint_names_expr]

    assert sorted(driven) == sorted(SO101_JOINTS)


def test_its_drives_take_the_servo_model_from_the_layout():
    servo = read_layout().arm_servo
    arm, gripper = SO101_CFG.actuators["servos"], SO101_CFG.actuators["gripper"]

    for drive in (arm, gripper):
        assert (drive.stiffness, drive.damping, drive.armature) == (
            servo.kp,
            servo.damping,
            servo.armature,
        )
    assert arm.joint_effort_limit == servo.forcerange
    assert gripper.joint_effort_limit == pytest.approx(
        servo.forcerange * servo.gripper_torque_fraction
    )
