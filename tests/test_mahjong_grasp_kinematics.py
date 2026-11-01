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

"""Run where Newton is: the arm's kinematics with the gripper turned, as a
top-down grasp needs it."""

import math
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("newton")

from scipy.spatial.transform import Rotation

from mahjong_lab.layout import read_grasp, read_layout
from mahjong_lab.scripted.grasp import grasp
from mahjong_lab.scripted.kinematics import (
    IK_TOLERANCE,
    ROTATION_TOLERANCE,
    SEEDS,
    ArmKinematics,
    tilted,
    top_down,
)
from mahjong_lab.scripts.check_grasp import stale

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


def test_tilted_leans_the_fingers_outward_the_camera_up():
    azimuth = np.radians([0.0, 30.0, -60.0])
    tilt = np.radians([20.0, 20.0, 20.0])
    tangent = np.stack([-np.sin(azimuth), np.cos(azimuth), 0 * azimuth], -1)
    for a, t, rotation in zip(
        azimuth, tilt, tilted(azimuth, tilt, tangent), strict=True
    ):
        matrix = Rotation.from_quat(rotation).as_matrix()
        fingers = matrix @ [0, 0, -1]
        outward = np.array([math.cos(a), math.sin(a), 0.0])
        np.testing.assert_allclose(fingers @ outward, math.sin(t), atol=1e-9)
        np.testing.assert_allclose(fingers[2], -math.cos(t), atol=1e-9)
        assert abs((matrix @ [1, 0, 0])[2]) < 1e-9  # the jaws close level
        assert (matrix @ [0, 1, 0])[2] > 0  # the camera's side up


def test_tilted_straight_down_is_top_down_the_camera_outward():
    azimuth = np.radians([10.0])
    across = np.array([[math.cos(0.4), math.sin(0.4), 0.0]])
    matrix = Rotation.from_quat(tilted(azimuth, np.zeros(1), across)[0]).as_matrix()
    np.testing.assert_allclose(matrix @ [0, 0, -1], [0, 0, -1], atol=1e-9)
    np.testing.assert_allclose(abs(matrix[:, 0] @ across[0]), 1.0, atol=1e-9)
    outward = np.array([math.cos(azimuth[0]), math.sin(azimuth[0]), 0.0])
    assert matrix[:, 1] @ outward >= 0
    flipped = Rotation.from_quat(tilted(azimuth, np.zeros(1), across, True)[0])
    assert flipped.as_matrix()[:, 1] @ outward <= 0


def test_solve_tilted_grasps_the_pads_far_corner(kinematics):
    layout = read_layout()
    arm = np.array(layout.arm.pos)
    corner = np.array(layout.pad.center_xy) + np.array(layout.pad.size_xy) / 2
    inset = math.hypot(*layout.tile_size[:2]) / 2
    target = np.array([*(corner - inset - arm[:2]), layout.pad.top_z + 0.0085 - arm[2]])
    hold = grasp(layout, kinematics)
    rng = np.random.default_rng(0)
    for yaw in np.radians([0.0, 45.0, 90.0]):
        across = np.tile([math.cos(yaw), math.sin(yaw), 0.0], (SEEDS, 1))
        found = []
        # The camera up, else the other way round, as check_grasp and the
        # policy try them.
        for flip in (False, True):
            q, rotations, ok = kinematics.solve_tilted(
                hold.point,
                np.tile(target, (SEEDS, 1)),
                np.full(SEEDS, math.radians(24)),
                across,
                kinematics.random_starts(rng, SEEDS),
                flip=flip,
            )
            if ok.any():
                found.append((q[ok][:1], rotations[ok][:1]))
        assert found, f"no grasp at yaw {math.degrees(yaw):.0f}"
        q, rotation = found[0]
        assert kinematics.check_pose(hold.point, target[None], rotation, q)[0]


def test_grasp_json_holds_the_policies_grasp(kinematics):
    point = grasp(read_layout(), kinematics).point
    known = read_grasp()
    assert stale(point, known) == []
    assert stale(point + [0.0, 0.0, 1e-4], known) == ["grasp_point_in_gripper_m"]
    assert stale(point, replace(known, tile_slide=0.005)) == ["tile_slide_m"]
