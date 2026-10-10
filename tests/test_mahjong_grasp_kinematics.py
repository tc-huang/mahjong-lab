"""Run where Newton is: the arm's kinematics with the gripper turned, as a
top-down grasp needs it."""

import math

import numpy as np
import pytest

pytest.importorskip("newton")

from scipy.spatial.transform import Rotation

from env.mahjong.layout import read_layout
from env.mahjong.scripted.kinematics import (
    IK_TOLERANCE,
    ROTATION_TOLERANCE,
    SEEDS,
    ArmKinematics,
    top_down,
)

YAWS = np.radians([0.0, 90.0, -135.0])
RADII = (0.12, 0.20)
"""From the pan axis, within the reach of a top-down grasp."""


@pytest.fixture(scope="module")
def kinematics() -> ArmKinematics:
    return ArmKinematics(read_layout(), batch=SEEDS)


def test_top_down_points_the_fingers_down():
    for yaw, rotation in zip(YAWS, top_down(YAWS), strict=True):
        matrix = Rotation.from_quat(rotation).as_matrix()
        np.testing.assert_allclose(matrix @ [0, 0, -1], [0, 0, -1], atol=1e-12)
        np.testing.assert_allclose(
            matrix @ [1, 0, 0], [math.cos(yaw), math.sin(yaw), 0], atol=1e-12
        )


@pytest.mark.parametrize("radius", RADII)
@pytest.mark.parametrize("yaw", YAWS)
def test_solve_pose_turns_and_places_the_gripper(kinematics, radius, yaw):
    layout = read_layout()
    arm = np.array(layout.arm.pos)
    pan = np.array(layout.pan_axis_xy) - arm[:2]
    point = kinematics.tip + [0.017, 0.0, 0.001]
    target = np.array([pan[0] + radius, pan[1], layout.pad.top_z + 0.0085 - arm[2]])
    targets = np.tile(target, (SEEDS, 1))
    rotations = np.tile(top_down(yaw)[0], (SEEDS, 1))
    starts = kinematics.random_starts(np.random.default_rng(0), SEEDS)
    q = kinematics.solve_pose(point, targets, rotations, starts)
    good = kinematics.check_pose(point, targets, rotations, q)
    assert good.any(), "no start solved"
    origin, rotation = kinematics.gripper_pose(q[good])
    assert np.linalg.norm(origin + rotation.apply(point) - target, axis=1).max() < (
        IK_TOLERANCE
    )
    turned = (rotation.inv() * Rotation.from_quat(rotations[: len(origin)])).magnitude()
    assert turned.max() < ROTATION_TOLERANCE


def test_check_pose_rejects_a_turned_gripper(kinematics):
    layout = read_layout()
    arm = np.array(layout.arm.pos)
    pan = np.array(layout.pan_axis_xy) - arm[:2]
    point = kinematics.tip
    target = np.array([pan[0] + RADII[0], pan[1], layout.pad.top_z + 0.0085 - arm[2]])
    targets = np.tile(target, (SEEDS, 1))
    rotations = np.tile(top_down(0.0)[0], (SEEDS, 1))
    starts = kinematics.random_starts(np.random.default_rng(0), SEEDS)
    q = kinematics.solve_pose(point, targets, rotations, starts)
    good = kinematics.check_pose(point, targets, rotations, q)
    assert good.any()
    turned = np.tile(top_down(math.radians(1.0))[0], (SEEDS, 1))
    assert not kinematics.check_pose(point, targets, turned, q)[good].any()
