"""Run where Newton is: the scripted policy's plans for environment 0's
first episodes, planned offline from the rest pose as the reach env starts
them. The seventh once flipped the arm's configuration on its way down and
pushed its tile."""

import numpy as np
import pytest

pytest.importorskip("newton")

from env.mahjong.assets import SO101_JOINTS, SO101_REST_DEG
from env.mahjong.layout import read_layout, read_reach
from env.mahjong.scripted.kinematics import FLOAT_TOLERANCE, IK_TOLERANCE
from env.mahjong.scripted.reach_policy import SPEED_FRACTION, ReachPolicy, policy_rng
from env.mahjong.tasks.reach.sampling import Sampler, episode_rng
from env.mahjong.tasks.reach.spec import ReachSpec

EPISODES = 8
REST = np.radians([SO101_REST_DEG[j] for j in SO101_JOINTS])
UP = np.array([0.0, 0.0, 1.0])


@pytest.fixture(scope="module")
def planned():
    """Each episode's plan, and its tip and lowest collider at each step."""
    layout = read_layout()
    sampler = Sampler(ReachSpec(num_tiles=1), layout, read_reach())
    policy = ReachPolicy(layout, 1, coulomb=True)
    face_z = layout.pad.top_z + layout.tile_size[2]
    plans = []
    for episode in range(EPISODES):
        xy = sampler.sample(episode_rng(0, 0, episode)).target.xy
        face = np.array([*xy, face_z]) - np.array(layout.arm.pos)
        plan = policy.reset(0, policy_rng(0, 0, episode), REST, face, UP)
        tip, lowest = policy.kinematics.forward(plan.q)
        plans.append((plan, tip, lowest))
    return plans


def test_the_descent_keeps_the_tip_on_the_hovers_vertical(planned):
    for plan, tip, _ in planned:
        stopped = np.flatnonzero(np.abs(plan.qd[:-1]).max(axis=1) == 0)
        descent = tip[stopped[0] :]
        across = np.linalg.norm(descent[:, :2] - plan.hover[:2], axis=1)

        assert across.max() < IK_TOLERANCE


def test_nothing_goes_below_the_hover(planned):
    for plan, _, lowest in planned:
        assert lowest.min() >= plan.hover[2] - FLOAT_TOLERANCE


def test_no_joint_outruns_the_planned_speed(planned):
    top = SPEED_FRACTION * read_layout().arm_servo.max_velocity

    for plan, _, _ in planned:
        assert np.abs(plan.qd).max() <= top + FLOAT_TOLERANCE
