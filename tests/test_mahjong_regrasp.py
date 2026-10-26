"""Run where Newton is: Regrasp taking an environment over from a learned
policy whose jaws closed on a tile turned, and grasping it again; planned
offline from the tray policy's grasps, the wrist turned a quarter."""

import math

import numpy as np
import pytest

pytest.importorskip("newton")

from mahjong_lab.assets import SO101_JOINTS, SO101_REST_DEG
from mahjong_lab.layout import read_grasp, read_layout, read_reach
from mahjong_lab.scripted.grasp import GRIPPER_CLOSED, GRIPPER_OPEN
from mahjong_lab.scripted.planning import policy_rng
from mahjong_lab.scripted.regrasp import (
    DOWN_M,
    DOWN_TOLERANCE_M,
    HEADING_TOLERANCE_RAD,
    OPEN_S,
    RISE_M,
    SETTLED_STEPS,
    TRIES,
    UP_TOLERANCE_M,
    Regrasp,
)
from mahjong_lab.scripted.tray_policy import TrayPolicy
from mahjong_lab.tasks.common.sampling import episode_rng
from mahjong_lab.tasks.common.spec import CONTROL_HZ
from mahjong_lab.tasks.tray.sampling import sampler
from mahjong_lab.tasks.tray.spec import tray_spec

REST = np.radians([SO101_REST_DEG[j] for j in SO101_JOINTS])
LAYOUT = read_layout()
CENTER_Z = LAYOUT.pad.top_z + LAYOUT.tile_size[2] / 2
EPISODES = 3
ROLL = SO101_JOINTS.index("wrist_roll")
ACROSS_LENGTH = 0.19
"""The gripper's reading [rad] on a tile closed across its 29 mm length."""
ACROSS_WIDTH = 0.095
"""The gripper's reading [rad] on a tile closed across its 22 mm width."""
NUM_ENVS = 6


def target(e: int):
    """Episode e's target: its center in the arm's frame, and its yaw."""
    laying = sampler(tray_spec(7, "twos"), LAYOUT, read_reach(), read_grasp())
    tile = laying.sample(episode_rng(0, 0, e)).tiles[0]
    return np.array([*tile.xy, CENTER_Z]) - np.array(LAYOUT.arm.pos), tile.yaw


def grasp_points(regrasp, q):
    kin = regrasp.kinematics
    out = []
    for i in range(0, len(q), kin.batch):
        origin, rotation = kin.gripper_pose(q[i : i + kin.batch].astype(np.float32))
        out.append(origin + rotation.apply(regrasp.point))
    return np.concatenate(out)


def jaw_headings(regrasp, q):
    """The way the jaws close, seen from above, (n, 2) unit."""
    kin = regrasp.kinematics
    out = []
    for i in range(0, len(q), kin.batch):
        _, rotation = kin.gripper_pose(q[i : i + kin.batch].astype(np.float32))
        out.append(rotation.apply([1.0, 0.0, 0.0])[:, :2])
    x = np.concatenate(out)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def regrasp():
    return Regrasp(LAYOUT, NUM_ENVS, coulomb=True)


@pytest.fixture(scope="module")
def turned_grasps(regrasp):
    """Where the tray policy's jaws close on episode e's target, the wrist
    turned a quarter, as a learned policy leaves it, reading
    ACROSS_LENGTH."""
    policy = TrayPolicy(LAYOUT, 1, coulomb=True)
    out = []
    for e in range(EPISODES):
        center, yaw = target(e)
        plan = policy.reset(0, policy_rng(0, 0, e), REST, center, yaw)
        closed = dict(plan.pick.phases)["close"]
        q = plan.pick.q[closed - 1].astype(np.float64)
        quarter = math.pi / 2
        kin = regrasp.kinematics
        q[ROLL] += quarter if q[ROLL] + quarter <= kin.upper[ROLL] else -quarter
        q[-1] = ACROSS_LENGTH
        out.append(q)
    return out


@pytest.fixture(scope="module")
def plans(regrasp, turned_grasps):
    out = []
    for q0 in turned_grasps:
        plan = regrasp.plan(q0)
        assert plan is not None
        out.append((q0, plan))
    return out


def test_the_jaws_open_where_they_closed_first(plans):
    opening = math.ceil(OPEN_S * CONTROL_HZ)
    for q0, (q, _, _) in plans:
        np.testing.assert_allclose(
            q[:opening, :-1], np.tile(q0[:-1], (opening, 1)), atol=1e-6
        )
        assert q[opening - 1, -1] == pytest.approx(GRIPPER_OPEN, abs=1e-6)


def test_the_grasp_point_rises_then_comes_back_down_where_it_was(regrasp, plans):
    for q0, (q, _, _) in plans:
        here = grasp_points(regrasp, q0[None])[0]
        points = grasp_points(regrasp, q)
        assert points[:, 2].max() >= here[2] + RISE_M - UP_TOLERANCE_M
        miss = np.linalg.norm(points[-1] - (here + [0.0, 0.0, DOWN_M]))
        assert miss < DOWN_TOLERANCE_M


def test_the_jaws_end_a_quarter_turn_from_where_they_closed(regrasp, plans):
    for q0, (q, _, _) in plans:
        before, after = jaw_headings(regrasp, np.stack([q0, q[-1]]))
        assert abs(before @ after) < math.sin(HEADING_TOLERANCE_RAD)


def test_the_jaws_close_again_and_hold(plans):
    for _, (q, qd, _) in plans:
        assert q[-1, -1] == pytest.approx(GRIPPER_CLOSED, abs=1e-6)
        np.testing.assert_allclose(qd[-1], 0.0, atol=1e-6)


def test_every_regrasp_step_keeps_to_the_joint_limits(regrasp, plans):
    lower, upper = regrasp.kinematics.lower, regrasp.kinematics.upper
    for _, (q, _, _) in plans:
        assert (q[:, :-1] >= lower[:-1] - 1e-6).all()
        assert (q[:, :-1] <= upper[:-1] + 1e-6).all()


def steps(regrasp, q, action, active, readings):
    """Call regrasp once per row of readings, (steps, envs), the gripper
    reading so; returns each step's goals."""
    out = []
    for reading in readings:
        here = q.copy()
        here[:, -1] = reading
        out.append(regrasp(here, action, active))
    return out


def test_only_a_settled_turned_grasp_while_closing_is_taken_over(
    regrasp, turned_grasps
):
    """Env 0 settles turned while the policy closes the jaws; 1 across the
    width; 2 on nothing; 3 turned with the policy opening the jaws; 4
    turned, its episode over; 5 turned but still moving."""
    regrasp.reset()
    q = np.tile(turned_grasps[0], (NUM_ENVS, 1))
    action = q.copy()
    action[:, -1] = GRIPPER_CLOSED
    action[3, -1] = GRIPPER_OPEN
    active = np.array([True, True, True, True, False, True])
    readings = np.tile(
        [ACROSS_LENGTH, ACROSS_WIDTH, GRIPPER_CLOSED, ACROSS_LENGTH, ACROSS_LENGTH, 0],
        (SETTLED_STEPS + 1, 1),
    )
    readings[:, 5] = np.where(np.arange(SETTLED_STEPS + 1) % 2, 0.16, 0.21)

    goals = steps(regrasp, q, action, active, readings[:-1])
    assert not regrasp.taking_over().any()
    for step in goals:
        np.testing.assert_array_equal(step, action)

    last = steps(regrasp, q, action, active, readings[-1:])[0]
    assert list(regrasp.taking_over()) == [True] + [False] * (NUM_ENVS - 1)
    assert not np.array_equal(last[0], action[0])
    np.testing.assert_array_equal(last[1:], action[1:])


def test_it_hands_back_and_tries_at_most_tries_times(regrasp, turned_grasps):
    regrasp.reset()
    q = np.tile(turned_grasps[0], (NUM_ENVS, 1))
    action = q.copy()
    action[:, -1] = GRIPPER_CLOSED
    active = np.zeros(NUM_ENVS, bool)
    active[0] = True
    for attempt in range(1, TRIES + 1):
        while not regrasp.taking_over()[0]:
            steps(regrasp, q, action, active, [[ACROSS_LENGTH] * NUM_ENVS])
        plan = regrasp.plans[0]
        assert plan is not None and regrasp.tries[0] == attempt
        steps(regrasp, q, action, active, [[ACROSS_LENGTH] * NUM_ENVS] * len(plan[0]))
        assert not regrasp.taking_over()[0]
        assert regrasp.done[0] == attempt

    after = steps(
        regrasp, q, action, active, [[ACROSS_LENGTH] * NUM_ENVS] * 3 * SETTLED_STEPS
    )
    assert not regrasp.taking_over()[0]
    for step in after:
        np.testing.assert_array_equal(step, action)
