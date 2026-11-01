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

"""Run where Newton is: a varying tray policy's plans (scripted.tray_policy's
vary), its takeovers, the room its grasps keep, and plans for an arm whose
base stands off where layout.json puts it; planned offline, as
test_mahjong_tray_plan.py's."""

import math

import numpy as np
import pytest

pytest.importorskip("newton")

from scipy.spatial.transform import Rotation

from mahjong_lab.assets import SO101_JOINTS, SO101_REST_DEG
from mahjong_lab.layout import read_grasp, read_layout, read_reach
from mahjong_lab.scripted.grasp import (
    PICK_HOVER,
    TILE_OFF_FIXED_JAW,
    TILE_OFF_FIXED_JAW_RANGE,
)
from mahjong_lab.scripted.kinematics import IK_TOLERANCE
from mahjong_lab.scripted.moves import APPROACH_SPEED_RANGE, PICK_HOVER_RANGE, Moves
from mahjong_lab.scripted.planning import policy_rng
from mahjong_lab.scripted.takeover import TakeoverPolicy
from mahjong_lab.scripted.trajectory import min_jerk
from mahjong_lab.scripted.tray_policy import TrayPolicy
from mahjong_lab.tasks.common.sampling import episode_rng
from mahjong_lab.tasks.tray.sampling import rooms, sampler
from mahjong_lab.tasks.tray.spec import tray_spec

EPISODES = 6
REST = np.radians([SO101_REST_DEG[j] for j in SO101_JOINTS])
LAYOUT = read_layout()
CENTER_Z = LAYOUT.pad.top_z + LAYOUT.tile_size[2] / 2
STILL_RAD = 1e-4
"""A step over which no arm joint turns more than this is still."""


def targets(spread: float = 0.0):
    """Each episode's target center, in the arm's frame, and yaw."""
    spec = tray_spec(7, "twos")
    spec = type(spec)(**{**spec.__dict__, "grasp_spread_m": spread})
    laying = sampler(spec, LAYOUT, read_reach(), read_grasp())
    for e in range(EPISODES):
        target = laying.sample(episode_rng(0, 0, e)).target
        yield np.array([*target.xy, CENTER_Z]) - np.array(LAYOUT.arm.pos), target.yaw


def grasp_points(policy, q, point):
    batch = policy.kinematics.batch
    out = []
    for i in range(0, len(q), batch):
        origin, rotation = policy.kinematics.gripper_pose(
            q[i : i + batch].astype(np.float32)
        )
        out.append(origin + rotation.apply(point))
    return np.concatenate(out)


def ends(moves) -> dict[str, tuple[int, int]]:
    out, start = {}, 0
    for name, end in moves.phases:
        out[name] = (start, end)
        start = end
    return out


def fingers(plan) -> np.ndarray:
    return Rotation.from_quat(plan.grasp_rotation).apply([0.0, 0.0, -1.0])


@pytest.fixture(scope="module")
def varied():
    spread = TILE_OFF_FIXED_JAW_RANGE[1] - TILE_OFF_FIXED_JAW
    policy = TrayPolicy(LAYOUT, 1, coulomb=True, detour=True, vary=True)
    plans = []
    for e, (center, yaw) in enumerate(targets(spread)):
        plan = policy.reset(0, policy_rng(0, 0, e), REST, center, yaw)
        policy.steps[0] = len(plan.pick.q)
        policy.place(0, plan.grasp_point, 0.0)
        plans.append((plan, center))
    return policy, plans


def test_moves_blended_end_where_the_second_does_without_stopping():
    a = Moves(*min_jerk(np.array([[0.0, 0.0], [1.0, 0.0]]), 30, 30))
    b = Moves(*min_jerk(np.array([[1.0, 0.0], [1.0, 2.0]]), 20, 30))
    a = Moves.join([("a", a)])
    b = Moves.join([("b", b)])
    c = Moves.blend(a, b, 0.3)
    assert len(c.q) == 30 + 20 - 6
    np.testing.assert_allclose(c.q[-1], [1.0, 2.0])
    assert c.phases == (("a", 24), ("b", 44))
    speed = np.linalg.norm(np.diff(c.q, axis=0), axis=1)
    assert speed[5:-5].min() > 1e-3
    np.testing.assert_allclose(c.qd[24], a.qd[24] + b.qd[0])


def test_each_pick_draws_its_grasp_hover_and_speed_within_their_ranges(varied):
    policy, plans = varied
    offs, hovers, speeds = [], [], []
    for plan, _ in plans:
        off = plan.grasp_point[0] - policy.hold.point[0] + TILE_OFF_FIXED_JAW
        offs.append(off)
        hovers.append(plan.hover)
        speeds.append(plan.approach_speed)
    for values, (lo, hi) in (
        (offs, TILE_OFF_FIXED_JAW_RANGE),
        (hovers, PICK_HOVER_RANGE),
        (speeds, APPROACH_SPEED_RANGE),
    ):
        assert lo - 1e-9 <= min(values) and max(values) <= hi + 1e-9
        assert len(set(np.round(values, 6))) == len(values)


def test_the_grasp_comes_straight_down_onto_the_tile_from_its_hover(varied):
    policy, plans = varied
    for plan, center in plans:
        close = ends(plan.pick)["close"][0]
        points = grasp_points(policy, plan.pick.q[:close], plan.grasp_point)
        np.testing.assert_allclose(points[-1], center, atol=IK_TOLERANCE)
        offsets = points - center
        along = offsets @ fingers(plan)
        # Below half the hover the blend has ended: the line itself.
        low = -along < 0.5 * plan.hover
        across = offsets[low] - np.outer(along[low], fingers(plan))
        assert np.abs(across).max() < IK_TOLERANCE


def test_the_arm_never_stops_between_its_start_and_the_close(varied):
    _, plans = varied
    for plan, _ in plans:
        close = ends(plan.pick)["close"][0]
        turn = np.abs(np.diff(plan.pick.q[:close, :-1], axis=0)).max(axis=1)
        # A move starts and ends at rest: a few slow steps at either end.
        assert turn[4:-4].min() > STILL_RAD


def test_the_jaws_lift_the_tile_as_soon_as_they_close(varied):
    policy, plans = varied
    for plan, center in plans:
        names = [n for n, _ in plan.pick.phases]
        assert "grip" not in names
        lift = ends(plan.pick)["lift"][0]
        points = grasp_points(policy, plan.pick.q[lift : lift + 8], plan.grasp_point)
        assert points[-1, 2] - center[2] > 0.001
        lifted = grasp_points(policy, plan.pick.q[-1:], plan.grasp_point)[0]
        np.testing.assert_allclose(
            lifted, center - PICK_HOVER * fingers(plan), atol=IK_TOLERANCE
        )


def test_the_place_lowers_the_tile_into_the_pocket_without_stopping(varied):
    policy, plans = varied
    for plan, _ in plans:
        settle = ends(plan.place)["settle"][0]
        points = grasp_points(
            policy, plan.place.q[settle - 1 : settle], plan.grasp_point
        )
        np.testing.assert_allclose(points[0], policy.seated, atol=IK_TOLERANCE)
        turn = np.abs(np.diff(plan.place.q[:settle, :-1], axis=0)).max(axis=1)
        assert turn[4:-4].min() > STILL_RAD


@pytest.mark.sim
def test_a_varying_takeover_rises_into_the_pick_without_stopping():
    policy = TakeoverPolicy(LAYOUT, 1, coulomb=True, detour=True, vary=True)
    for e, (center, yaw) in enumerate(targets(0.01)):
        if e == 3:
            break
        plan = TrayPolicy.reset(policy, 0, policy_rng(0, 1, e), REST, center, yaw)
        q = plan.pick.q[: ends(plan.pick)["close"][0]]
        heights = grasp_points(policy, q, plan.grasp_point)[:, 2] - center[2]
        start = q[int(np.argmin(np.abs(heights - 0.012)))].astype(np.float64)
        taken = policy.take_over_pick(0, np.random.default_rng(e), start, center, yaw)
        assert taken is not None
        names = [n for n, _ in taken.pick.phases]
        assert names[:2] == ["rise", "approach"]
        close = ends(taken.pick)["close"][0]
        turn = np.abs(np.diff(taken.pick.q[:close, :-1], axis=0)).max(axis=1)
        assert turn[4:-4].min() > STILL_RAD


def test_the_room_grows_along_the_tile_by_the_grasps_spread():
    spec = tray_spec(7, "twos")
    spread = type(spec)(**{**spec.__dict__, "grasp_spread_m": 0.006})
    for (far, x, y), (far2, x2, y2) in zip(
        rooms(spec, LAYOUT, read_grasp()),
        rooms(spread, LAYOUT, read_grasp()),
        strict=True,
    ):
        assert far == far2 and y == y2
        assert math.isclose(x2 - x, 0.006, abs_tol=1e-9)


def test_a_moved_arm_plans_onto_the_tile_and_into_the_pocket_from_where_it_stands():
    turn = Rotation.from_euler("z", math.radians(3)).as_matrix()
    shift = np.array([0.004, -0.003, 0.005])
    policy = TrayPolicy(LAYOUT, 1, coulomb=True, vary=True)
    policy.set_frame(0, turn, shift)
    seated = policy.seated_nominal
    for e, (center, yaw) in enumerate(targets(0.006)):
        if e == 3:
            break
        # The tile stays where layout.json's arm saw it; this arm sees it
        # from where it stands.
        here = turn.T @ (center - shift)
        plan = policy.reset(0, policy_rng(0, 0, e), REST, here, yaw - math.radians(3))
        close = ends(plan.pick)["close"][0]
        at = grasp_points(policy, plan.pick.q[close - 1 : close], plan.grasp_point)
        np.testing.assert_allclose(at[0], here, atol=IK_TOLERANCE)
        policy.steps[0] = len(plan.pick.q)
        policy.place(0, plan.grasp_point, 0.0)
        np.testing.assert_allclose(policy.seated, turn.T @ (seated - shift))
        assert plan.place is not None
        settle = ends(plan.place)["settle"][0]
        down = grasp_points(policy, plan.place.q[settle - 1 : settle], plan.grasp_point)
        np.testing.assert_allclose(turn @ down[0] + shift, seated, atol=IK_TOLERANCE)


def test_clear_takes_the_pad_from_where_the_arm_stands():
    policy = TrayPolicy(LAYOUT, 1, coulomb=True)
    center, yaw = next(targets())
    plan = policy.reset(0, policy_rng(0, 0, 0), REST, center, yaw)
    bottom = plan.pick.q[ends(plan.pick)["close"][0] : ends(plan.pick)["close"][0] + 1]
    _, lowest = policy.kinematics.forward(bottom.astype(np.float32))
    assert policy.clear(bottom.astype(np.float32))[0]
    # The arm standing lower by more than its lowest point clears the pad.
    above = float(lowest[0] - policy.clear.pad_top)
    policy.clear.set_frame(np.eye(3), np.array([0.0, 0.0, -above - 0.002]))
    assert not policy.clear(bottom.astype(np.float32))[0]
    policy.clear.set_frame(np.eye(3), np.zeros(3))


def test_a_moved_tray_takes_the_tile_into_its_pocket_along_it():
    arm_turn = Rotation.from_euler("z", math.radians(3)).as_matrix()
    arm_shift = np.array([0.004, -0.003, 0.002])
    tray_yaw, tray_shift = math.radians(-4), np.array([-0.005, 0.004, 0.0])
    policy = TrayPolicy(LAYOUT, 1, coulomb=True, vary=True)
    policy.set_frame(0, arm_turn, arm_shift)
    policy.set_tray(0, tray_yaw, tray_shift)
    center, yaw = next(targets(0.006))
    here = arm_turn.T @ (center - arm_shift)
    plan = policy.reset(0, policy_rng(0, 0, 0), REST, here, yaw - math.radians(3))
    policy.steps[0] = len(plan.pick.q)
    policy.place(0, plan.grasp_point, 0.0)
    assert plan.place is not None
    # Into the pocket where the tray stands, as this arm sees it.
    seated = arm_turn.T @ (policy.seated_nominal + tray_shift - arm_shift)
    np.testing.assert_allclose(policy.seated, seated)
    settle = ends(plan.place)["settle"][0]
    down = grasp_points(policy, plan.place.q[settle - 1 : settle], plan.grasp_point)
    np.testing.assert_allclose(down[0], seated, atol=IK_TOLERANCE)
    # The jaws close across the pocket's long axis, the tray's x, so the
    # tile's long side lies along it: in the scene, at the tray's yaw.
    jaws = arm_turn @ Rotation.from_quat(plan.place_rotation).apply([1.0, 0.0, 0.0])
    across = math.atan2(jaws[1], jaws[0]) - (tray_yaw + math.pi / 2)
    assert abs(math.remainder(across, math.pi)) < math.radians(0.5)
