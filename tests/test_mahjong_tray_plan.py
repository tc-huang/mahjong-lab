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

"""Run where Newton is: the tray policy's plans for environment 0's first
episodes, planned offline from the rest pose as the tray env starts them,
the place planned with the tile square in the hand, as grasped."""

import math

import numpy as np
import pytest

pytest.importorskip("newton")

from scipy.spatial.transform import Rotation

from mahjong_lab.assets import SO101_JOINTS, SO101_REST_DEG
from mahjong_lab.layout import read_grasp, read_layout, read_reach
from mahjong_lab.scripted.grasp import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    PICK_HOVER,
    POCKET_RELEASE,
)
from mahjong_lab.scripted.kinematics import IK_TOLERANCE, ROTATION_TOLERANCE
from mahjong_lab.scripted.planning import policy_rng
from mahjong_lab.scripted.tray_policy import TrayPolicy
from mahjong_lab.tasks.common.sampling import episode_rng
from mahjong_lab.tasks.tray.sampling import sampler
from mahjong_lab.tasks.tray.spec import tray_spec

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


@pytest.mark.sim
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


@pytest.mark.sim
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


@pytest.mark.sim
def test_every_step_keeps_to_the_joint_limits(planned):
    policy, plans = planned
    lower, upper = policy.kinematics.lower, policy.kinematics.upper
    for plan, _, _ in plans:
        for moves in (plan.pick, plan.place):
            assert (moves.q[:, :-1] >= lower[:-1] - 1e-6).all()
            assert (moves.q[:, :-1] <= upper[:-1] + 1e-6).all()


@pytest.mark.sim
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


@pytest.mark.sim
def test_the_planned_lift_holds_the_tile_where_the_grasp_does(planned):
    policy, plans = planned
    for plan, center, _ in plans:
        points, _ = grasp_points(policy, plan.pick.q[-1:])
        lifted = center - PICK_HOVER * fingers(plan)
        assert np.abs(points[0] - lifted).max() < IK_TOLERANCE


@pytest.mark.sim
def test_a_far_tile_is_grasped_with_the_fingers_leaning_out(planned):
    policy, _ = planned
    pan = policy.kinematics.pan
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


@pytest.fixture(scope="module")
def pushed():
    """The same episodes as planned's, planned by a policy that perturbs."""
    policy = TrayPolicy(LAYOUT, 1, coulomb=True, perturb=True)
    plans = []
    for e, (center, yaw) in enumerate(targets()):
        plan = policy.reset(0, policy_rng(0, 0, e), REST, center, yaw)
        policy.steps[0] = len(plan.pick.q)
        policy.place(0, policy.hold.point, 0.0)
        plans.append(plan)
    return policy, plans


def without(moves, phase):
    """moves' q without the steps of phase, if it has one."""
    ends = dict(moves.phases)
    if phase not in ends:
        return moves.q
    names = [name for name, _ in moves.phases]
    start = dict(moves.phases)[names[names.index(phase) - 1]]
    return np.concatenate([moves.q[:start], moves.q[ends[phase] :]])


@pytest.mark.sim
def test_pushes_leave_the_moves_as_planned_without_them(planned, pushed):
    _, plans = planned
    _, pushed_plans = pushed
    for (plan, _, _), with_pushes in zip(plans, pushed_plans, strict=True):
        np.testing.assert_array_equal(without(with_pushes.pick, "hover"), plan.pick.q)
        np.testing.assert_array_equal(
            without(with_pushes.place, "place_hover"), plan.place.q
        )


@pytest.mark.sim
def test_every_episode_is_pushed_off_its_pick_hover_and_held_there(pushed):
    _, plans = pushed
    for plan in plans:
        ends = dict(plan.pick.phases)
        assert "hover" in ends
        start, end = ends["approach"], ends["hover"]
        held = plan.pick.q[start:end]
        np.testing.assert_allclose(held, np.repeat(held[:1], len(held), 0), atol=1e-9)
        p = plan.perturbations[0]
        assert (p.start, p.end) == (start, end)


@pytest.mark.sim
def test_pushes_stay_within_their_ranges_and_never_go_lower(pushed):
    from mahjong_lab.scripted.moves import PICK_PUSHES, PLACE_PUSHES

    policy, plans = pushed
    for plan in plans:
        for p in plan.perturbations:
            ranges = PICK_PUSHES if p.start < len(plan.pick.q) else PLACE_PUSHES
            hover = plan.at(p.start)[0]
            batch = policy.kinematics.batch
            q = np.concatenate([hover[None], p.q])
            # The place's in-hand point is the grasp's: the fixture holds the
            # tile square, as grasped.
            points, _ = grasp_points(policy, q)
            lowest = np.concatenate(
                [
                    policy.kinematics.forward(q[i : i + batch])[1]
                    for i in range(0, len(q), batch)
                ]
            )
            offset = points[1:] - points[0]
            assert (
                np.linalg.norm(offset[:, :2], axis=1).max()
                <= ranges.across_max_m + 0.002
            )
            assert offset[:, 2].max() <= ranges.lift_m[1] + 0.002
            assert lowest[1:].min() >= lowest[0] - 1e-6
            np.testing.assert_allclose(p.q[-1], hover, atol=1e-6)
            assert np.allclose(p.q[:, -1], hover[-1])


@pytest.fixture(scope="module")
def detoured():
    """The same episodes as planned's, planned by a policy that detours."""
    policy = TrayPolicy(LAYOUT, 1, coulomb=True, detour=True)
    plans = []
    for e, (center, yaw) in enumerate(targets()):
        plan = policy.reset(0, policy_rng(0, 0, e), REST, center, yaw)
        policy.steps[0] = len(plan.pick.q)
        policy.place(0, policy.hold.point, 0.0)
        plans.append(plan)
    return policy, plans


def ends(moves) -> dict[str, tuple[int, int]]:
    """Each phase's first step and the step it ends before."""
    out, start = {}, 0
    for name, end in moves.phases:
        out[name] = (start, end)
        start = end
    return out


def longest_still(moves) -> int:
    """The most steps in a row over which no goal changes, the gripper's
    included."""
    still = np.all(np.abs(np.diff(moves.q, axis=0)) < 1e-9, axis=1)
    longest = run = 0
    for s in still:
        run = run + 1 if s else 0
        longest = max(longest, run)
    return longest


@pytest.mark.sim
def test_detours_change_only_the_way_to_each_descent(planned, detoured):
    _, plans = planned
    _, detoured_plans = detoured
    for (plan, _, _), d in zip(plans, detoured_plans, strict=True):
        for moves, plain, last in (
            (d.pick, plan.pick, "descend"),
            (d.place, plan.place, "lower"),
        ):
            assert [n for n, _ in moves.phases] == [n for n, _ in plain.phases]
            # From the grasp, or the tile on the pocket's floor, on: the same.
            after, plain_after = ends(moves)[last][1], ends(plain)[last][1]
            np.testing.assert_array_equal(moves.q[after:], plain.q[plain_after:])
            np.testing.assert_allclose(
                moves.q[after - 1], plain.q[plain_after - 1], atol=1e-9
            )
        if "pick" not in d.detours:
            np.testing.assert_array_equal(d.pick.q, plan.pick.q)
        if "place" not in d.detours:
            np.testing.assert_array_equal(d.place.q, plan.place.q)
    picks = sum("pick" in d.detours for d in detoured_plans)
    assert 0 < picks < len(detoured_plans)
    assert any("place" in d.detours for d in detoured_plans)


@pytest.mark.sim
def test_a_detour_goes_off_the_hover_within_a_pushs_ranges(planned, detoured):
    from mahjong_lab.scripted.moves import PICK_PUSHES

    policy, plans = planned
    _, detoured_plans = detoured
    for (plan, _, _), d in zip(plans, detoured_plans, strict=True):
        if "pick" not in d.detours:
            continue
        hover = plan.pick.q[ends(plan.pick)["approach"][1] - 1]
        off = d.pick.q[ends(d.pick)["approach"][1] - 1]
        points, _ = grasp_points(policy, np.stack([hover, off]))
        offset = points[1] - points[0]
        assert np.linalg.norm(offset[:2]) <= PICK_PUSHES.across_max_m + 0.002
        assert -0.002 <= offset[2] <= PICK_PUSHES.lift_m[1] + 0.002
        np.testing.assert_allclose(offset, d.detours["pick"][:3], atol=0.002)


@pytest.mark.sim
def test_a_detour_comes_back_through_the_hover_without_stopping(planned, detoured):
    policy, plans = planned
    _, detoured_plans = detoured
    for (plan, _, _), d in zip(plans, detoured_plans, strict=True):
        if "pick" not in d.detours:
            continue
        hover = plan.pick.q[ends(plan.pick)["approach"][1] - 1]
        start, end = ends(d.pick)["descend"]
        gaps = np.abs(d.pick.q[start:end, :-1] - hover[:-1]).max(axis=1)
        through = int(np.argmin(gaps))
        # Passing it between two control steps: within a step's move of it.
        step = np.abs(np.diff(d.pick.q[start:end, :-1], axis=0)).max(axis=1)
        assert gaps[through] <= step[max(through - 1, 0) : through + 1].max() + 1e-6
        assert np.abs(d.pick.qd[start + through, :-1]).max() > 0.01
        # On the way back the arm keeps clear, nothing below the hover's.
        back = d.pick.q[start : start + through]
        batch = policy.kinematics.batch
        lowest = np.concatenate(
            [
                policy.kinematics.forward(back[i : i + batch])[1]
                for i in range(0, len(back), batch)
            ]
        )
        hover_lowest = policy.kinematics.forward(hover[None])[1][0]
        assert lowest.min() >= hover_lowest - 1e-4
        assert all(
            policy.clear(back[i : i + batch]).all() for i in range(0, len(back), batch)
        )


@pytest.mark.sim
def test_no_pose_is_held_longer_than_a_policy_replans(planned, detoured):
    _, plans = planned
    _, detoured_plans = detoured
    for (plan, _, _), d in zip(plans, detoured_plans, strict=True):
        for moves in (plan.pick, plan.place, d.pick, d.place):
            # Ten actions run between two predictions in evaluation.
            assert longest_still(moves) <= 10


@pytest.mark.sim
def test_a_detouring_policy_labels_each_step_with_the_goals_it_sends(detoured):
    policy, _ = detoured
    policy.steps[0] = 0
    for _ in range(len(policy.plans[0].pick.q)):
        goals = policy.select_action()
        np.testing.assert_array_equal(goals, policy.pushed())


def test_a_policy_cannot_both_push_and_detour():
    with pytest.raises(ValueError):
        TrayPolicy(LAYOUT, 1, coulomb=True, perturb=True, detour=True)
