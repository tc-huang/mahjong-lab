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

"""Run where Newton is: the scripted policy taking an episode over from
where a learned one left the arm, low over another tile, or lowering its
tile beside the pocket; planned offline, as test_mahjong_tray_plan.py's."""

import numpy as np
import pytest

pytest.importorskip("newton")

from mahjong_lab.assets import SO101_JOINTS, SO101_REST_DEG
from mahjong_lab.layout import read_grasp, read_layout, read_reach
from mahjong_lab.scripted.grasp import GRIPPER_CLOSED
from mahjong_lab.scripted.kinematics import IK_TOLERANCE
from mahjong_lab.scripted.planning import policy_rng
from mahjong_lab.scripted.takeover import TakeoverPolicy
from mahjong_lab.scripted.trajectory import held_direction
from mahjong_lab.scripted.tray_policy import TrayPolicy
from mahjong_lab.tasks.common.sampling import episode_rng
from mahjong_lab.tasks.tray.sampling import sampler
from mahjong_lab.tasks.tray.spec import tray_spec

REST = np.radians([SO101_REST_DEG[j] for j in SO101_JOINTS])
LAYOUT = read_layout()
CENTER_Z = LAYOUT.pad.top_z + LAYOUT.tile_size[2] / 2
EPISODES = 3


def tiles(e: int):
    """Episode e's target and first decoy: centers in the arm's frame, and
    yaws."""
    laying = sampler(tray_spec(7, "twos"), LAYOUT, read_reach(), read_grasp())
    laid = laying.sample(episode_rng(0, 0, e)).tiles
    arm = np.array(LAYOUT.arm.pos)
    return [(np.array([*t.xy, CENTER_Z]) - arm, t.yaw) for t in laid[:2]]


def grasp_points(policy, q, point=None):
    point = policy.hold.point if point is None else point
    batch = policy.kinematics.batch
    out = []
    for i in range(0, len(q), batch):
        origin, rotation = policy.kinematics.gripper_pose(
            q[i : i + batch].astype(np.float32)
        )
        out.append(origin + rotation.apply(point))
    return np.concatenate(out)


@pytest.fixture(scope="module")
def policy():
    return TakeoverPolicy(LAYOUT, 2, coulomb=True)


@pytest.fixture(scope="module")
def reference():
    return TrayPolicy(LAYOUT, 1, coulomb=True)


def low_over(policy, center, yaw, e):
    """A pose partway down onto the tile at center: the pick's descent's,
    the grasp point about 20 mm above the tile's center."""
    plan = TrayPolicy.reset(policy, 1, policy_rng(0, 1, e), REST, center, yaw)
    start, end = 0, 0
    for name, stop in plan.pick.phases:
        if name == "descend":
            end = stop
            break
        start = stop
    q = plan.pick.q[start:end]
    heights = grasp_points(policy, q)[:, 2] - center[2]
    return q[int(np.argmin(np.abs(heights - 0.02)))].astype(np.float64)


@pytest.fixture(scope="module")
def picks(policy):
    out = []
    for e in range(EPISODES):
        (target, yaw), (decoy, decoy_yaw) = tiles(e)
        start = low_over(policy, decoy, decoy_yaw, e)
        plan = policy.take_over_pick(0, np.random.default_rng(e), start, target, yaw)
        assert plan is not None
        out.append((e, plan, start, target, yaw, decoy))
    return out


def test_a_pick_taken_over_low_rises_straight_up_first(policy, picks):
    for _, plan, start, _, _, decoy in picks:
        name, end = plan.pick.phases[0]
        assert name == "rise" and end > 1
        # Each step's pose is where the arm is to be at its end: the first
        # is already a little along the way.
        np.testing.assert_allclose(plan.pick.q[0, :-1], start[:-1], atol=2e-3)
        points = grasp_points(policy, plan.pick.q[:end])
        assert points[0, 2] - decoy[2] < 0.03
        assert np.abs(points[:, :2] - points[0, :2]).max() < 1e-3
        assert np.all(np.diff(points[:, 2]) >= -IK_TOLERANCE)
        assert points[-1, 2] >= policy.pick_rise_z - IK_TOLERANCE


def test_after_the_rise_the_pick_is_as_the_tray_policy_plans_it(picks, reference):
    for e, plan, _, target, yaw, _ in picks:
        _, end = plan.pick.phases[0]
        risen = plan.pick.q[end - 1].copy()
        same = reference.reset(0, np.random.default_rng(e), risen, target, yaw)
        np.testing.assert_array_equal(plan.pick.q[end:], same.pick.q)
        assert [n for n, _ in plan.pick.phases[1:]] == [n for n, _ in same.pick.phases]
        assert plan.grasp_tilt == same.grasp_tilt


def test_a_pick_taken_over_from_high_does_not_rise(policy, reference):
    (target, yaw), _ = tiles(0)
    plan = policy.take_over_pick(0, np.random.default_rng(9), REST, target, yaw)
    assert plan.pick.phases[0] == ("rise", 1)
    same = reference.reset(0, np.random.default_rng(9), REST, target, yaw)
    np.testing.assert_array_equal(plan.pick.q[1:], same.pick.q)


def test_every_taken_over_step_keeps_to_the_joint_limits(policy, picks):
    lower, upper = policy.kinematics.lower, policy.kinematics.upper
    for _, plan, *_ in picks:
        assert (plan.pick.q[:, :-1] >= lower[:-1] - 1e-6).all()
        assert (plan.pick.q[:, :-1] <= upper[:-1] + 1e-6).all()


def test_a_place_taken_over_lifts_the_tile_then_places_it(policy):
    (target, yaw), _ = tiles(1)
    plan = TrayPolicy.reset(policy, 1, policy_rng(0, 1, 1), REST, target, yaw)
    policy.steps[1] = len(plan.pick.q)
    plan = policy.place(1, policy.hold.point, 0.0)
    # Partway down into the pocket, then turned off it about the pan axis.
    start, end = 0, 0
    for name, stop in plan.place.phases:
        if name == "lower":
            end = stop
            break
        start = stop
    low = plan.place.q[(start + end) // 2].astype(np.float64)
    low[0] += 0.03
    taken = policy.take_over_place(
        0, np.random.default_rng(3), low, policy.hold.point, 0.0
    )
    assert taken is not None
    np.testing.assert_array_equal(taken.grasp_point, policy.hold.point)
    names = [n for n, _ in taken.place.phases]
    assert names == ["transfer", "lower", "settle", "release", "released", "retreat"]
    centers = grasp_points(policy, taken.pick.q)
    assert np.abs(centers[:, :2] - centers[0, :2]).max() < 1e-3
    assert centers[-1, 2] >= policy.place_rise_z - IK_TOLERANCE
    np.testing.assert_allclose(taken.pick.q[:, -1], GRIPPER_CLOSED, atol=1e-6)
    released = dict(taken.place.phases)["release"]
    at = grasp_points(policy, taken.place.q[released - 1 : released])[0]
    np.testing.assert_allclose(at, policy.seated, atol=1e-3)


def test_acting_for_some_environments_leaves_the_others(policy, picks):
    plan = picks[0][1]
    policy.plans[0] = plan
    policy.steps[:] = 0
    policy.direction[:] = 0
    q, qd, qdd = plan.at(0)
    goals = policy.act_for([0])
    direction = held_direction(qd[None], np.zeros((1, len(q))))
    expected = policy.feedforward(q[None], qd[None], qdd[None], direction=direction)
    np.testing.assert_array_equal(goals, expected)
    assert list(policy.steps) == [1, 0]
