"""Run where Newton is: the tray policy's plans for environment 0's first
episodes, planned offline from the rest pose as the tray env starts them,
the place planned with the tile square in the hand, as grasped."""

import math

import numpy as np
import pytest

pytest.importorskip("newton")

from scipy.spatial.transform import Rotation

from env.mahjong.assets import SO101_JOINTS, SO101_REST_DEG
from env.mahjong.layout import read_grasp, read_layout, read_reach
from env.mahjong.scripted.grasp import GRIPPER_CLOSED, GRIPPER_OPEN, PICK_HOVER
from env.mahjong.scripted.kinematics import IK_TOLERANCE, ROTATION_TOLERANCE
from env.mahjong.scripted.reach_policy import policy_rng
from env.mahjong.scripted.tray_policy import POCKET_RELEASE, TrayPolicy
from env.mahjong.tasks.reach.sampling import episode_rng
from env.mahjong.tasks.tray.sampling import sampler
from env.mahjong.tasks.tray.spec import tray_spec

EPISODES = 8
REST = np.radians([SO101_REST_DEG[j] for j in SO101_JOINTS])
LAYOUT = read_layout()


def targets():
    """Each episode's target center, in the arm's frame, and yaw."""
    laying = sampler(tray_spec(7, "twos"), LAYOUT, read_reach(), read_grasp())
    center_z = LAYOUT.pad.top_z + LAYOUT.tile_size[2] / 2
    for e in range(EPISODES):
        target = laying.sample(episode_rng(0, 0, e)).target
        yield np.array([*target.xy, center_z]) - np.array(LAYOUT.arm.pos), target.yaw


@pytest.fixture(scope="module")
def planned():
    policy = TrayPolicy(LAYOUT, 1, coulomb=True)
    plans = []
    for e, (center, yaw) in enumerate(targets()):
        plan = policy.reset(0, policy_rng(0, 0, e), REST, center, yaw)
        policy.steps[0] = len(plan.pick.q)
        policy.place(0, policy.hold.point, 0.0)
        plans.append((plan, center, yaw))
    return policy, plans


def grasp_points(policy, q):
    batch = policy.kinematics.batch
    parts = []
    for i in range(0, len(q), batch):
        origin, rotation = policy.kinematics.gripper_pose(q[i : i + batch])
        parts.append((origin + rotation.apply(policy.hold.point), rotation))
    return np.concatenate([p for p, _ in parts]), [r for _, r in parts]


def straight_steps(moves, gripper):
    """The steps of moves whose gripper sits at gripper, still or not."""
    return np.flatnonzero(np.isclose(moves.q[:, -1], gripper))


def fingers(plan) -> np.ndarray:
    """(3,): which way the fingers point at the grasp."""
    return Rotation.from_quat(plan.grasp_rotation).apply([0.0, 0.0, -1.0])


def test_the_grasp_point_comes_along_the_fingers_onto_the_tile(planned):
    policy, plans = planned
    assert any(plan.grasp_tilt == 0 for plan, _, _ in plans)
    for plan, center, _ in plans:
        open_steps = straight_steps(plan.pick, GRIPPER_OPEN)
        points, _ = grasp_points(policy, plan.pick.q[open_steps])
        offsets = points - center
        near = np.linalg.norm(offsets, axis=1) < 0.04 - IK_TOLERANCE
        assert near.any()
        along = offsets[near] @ fingers(plan)
        across = offsets[near] - np.outer(along, fingers(plan))
        assert np.abs(across).max() < IK_TOLERANCE
        assert along.max() < IK_TOLERANCE
        assert points[:, 2].min() >= center[2] - IK_TOLERANCE


def test_the_fingers_lean_as_planned_with_the_jaws_across_the_tile(planned):
    policy, plans = planned
    for plan, _, yaw in plans:
        closing = straight_steps(plan.pick, GRIPPER_CLOSED)
        _, rotations = grasp_points(policy, plan.pick.q[closing[:1]])
        matrix = rotations[0].as_matrix()[0]
        np.testing.assert_allclose(matrix @ [0, 0, -1], fingers(plan), atol=1e-3)
        lean = math.acos(min(1.0, -fingers(plan)[2]))
        assert math.isclose(lean, plan.grasp_tilt, abs_tol=1e-3)
        across = abs(matrix[:, 0] @ [math.cos(yaw), math.sin(yaw), 0.0])
        assert across > math.cos(plan.grasp_tilt) - 1e-3


def test_every_step_keeps_to_the_joint_limits(planned):
    policy, plans = planned
    lower, upper = policy.kinematics.lower, policy.kinematics.upper
    for plan, _, _ in plans:
        for moves in (plan.pick, plan.place):
            assert (moves.q[:, :-1] >= lower[:-1] - 1e-6).all()
            assert (moves.q[:, :-1] <= upper[:-1] + 1e-6).all()


def test_the_tile_comes_straight_down_into_the_pocket_and_is_let_go(planned):
    policy, plans = planned
    for plan, _, _ in plans:
        closed = straight_steps(plan.place, GRIPPER_CLOSED)
        points, _ = grasp_points(policy, plan.place.q[closed])
        low = points[:, 2] < policy.seated[2] + 0.025 - IK_TOLERANCE
        assert low.any()
        assert np.abs(points[low, :2] - policy.seated[:2]).max() < IK_TOLERANCE
        # Square in the hand, the tile's y, its long side, is the gripper's.
        _, rotations = grasp_points(policy, plan.place.q[closed[-1:]])
        tile_y = rotations[0].apply([0.0, 1.0, 0.0])[0]
        assert abs(tile_y[0]) > math.cos(10 * ROTATION_TOLERANCE)
        assert math.isclose(plan.place.q[-1, -1], POCKET_RELEASE, abs_tol=1e-6)


def test_the_planned_lift_holds_the_tile_where_the_grasp_does(planned):
    policy, plans = planned
    for plan, center, _ in plans:
        points, _ = grasp_points(policy, plan.pick.q[-1:])
        lifted = center - PICK_HOVER * fingers(plan)
        assert np.abs(points[0] - lifted).max() < IK_TOLERANCE


def test_a_far_tile_is_grasped_with_the_fingers_leaning_out(planned):
    policy, _ = planned
    pan = policy.pan
    center_z = LAYOUT.pad.top_z + LAYOUT.tile_size[2] / 2 - LAYOUT.arm.pos[2]
    center = np.array([pan[0] + 0.30, pan[1], center_z])
    plan = policy.reset(0, policy_rng(0, 0, 99), REST, center, math.radians(45))
    assert plan.grasp_tilt > 0
    matrix = Rotation.from_quat(plan.grasp_rotation).as_matrix()
    fingers = matrix @ [0, 0, -1]
    assert fingers[0] > 0  # leaning outward, away from the pan axis
    open_steps = straight_steps(plan.pick, GRIPPER_OPEN)
    points, _ = grasp_points(policy, plan.pick.q[open_steps])
    near = np.linalg.norm(points - center, axis=1) < 0.04 - IK_TOLERANCE
    offsets = points[near] - center
    # On the line back along the fingers: no part across it.
    across = offsets - np.outer(offsets @ fingers, fingers)
    assert np.abs(across).max() < IK_TOLERANCE
