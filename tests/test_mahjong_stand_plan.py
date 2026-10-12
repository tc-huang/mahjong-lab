"""Run where Newton is: the stand policy's segments for environment 0's
first episodes, planned offline from the rest pose as the stand env starts
them, the tile taken to sit in the hand where the grasp holds it."""

import math

import numpy as np
import pytest

pytest.importorskip("newton")

from env.mahjong.layout import read_grasp, read_layout, read_reach, read_stand
from env.mahjong.scripted.grasp import GRIPPER_CLOSED
from env.mahjong.scripted.reach_policy import policy_rng
from env.mahjong.scripted.stand_policy import (
    GRIPPER_RELEASE,
    REST,
    STAND_TILT,
    StandPolicy,
    State,
)
from env.mahjong.tasks.reach.sampling import episode_rng
from env.mahjong.tasks.stand.sampling import sampler
from env.mahjong.tasks.stand.spec import stand_spec

EPISODES = 4
LAYOUT = read_layout()
SPEC = stand_spec(7, "twos")
ARM = np.array(LAYOUT.arm.pos)


def held(policy, q) -> State:
    """The state with the tile where the grasp holds it, at q's goals."""
    origin, rotation = policy.kinematics.gripper_pose(q[None].astype(np.float32))
    return State(
        q=q,
        tile_pos=origin[0] + rotation[0].apply(policy.held),
        tile_rot=rotation[0].as_matrix(),
    )


@pytest.fixture(scope="module")
def planned():
    from scipy.spatial.transform import Rotation

    policy = StandPolicy(LAYOUT, SPEC.spot_from_pan_m, 1, coulomb=True)
    laying = sampler(SPEC, LAYOUT, read_reach(), read_grasp(), read_stand())
    center_z = LAYOUT.pad.top_z + LAYOUT.tile_size[2] / 2
    plans = []
    for e in range(EPISODES):
        target = laying.sample(episode_rng(0, 0, e)).target
        rng = policy_rng(0, 0, e)
        start = State(
            q=REST.copy(),
            tile_pos=np.array([*target.xy, center_z]) - ARM,
            tile_rot=Rotation.from_euler("z", target.yaw).as_matrix(),
        )
        pick = policy.pick(rng, start)
        lay = (
            None
            if pick is None
            else policy.lay_down(rng, held(policy, pick.q[-1]), pick.q[-1])
        )
        tip = None if lay is None else policy.tip_up(held(policy, lay.q[-1]), lay.q[-1])
        leave = None if tip is None else policy.leave(tip.q[-1])
        plans.append((start, pick, lay, tip, leave))
    return policy, plans


def test_every_episodes_segments_are_planned(planned):
    _, plans = planned
    assert all(None not in plan for plan in plans)


def test_the_grasp_holds_the_tile_where_it_lies(planned):
    policy, plans = planned
    for start, pick, *_ in plans:
        grasped = pick.q[pick.phases[1][1] - 1]
        at = held(policy, grasped)
        assert np.linalg.norm(at.tile_pos - start.tile_pos) < 1e-3
        assert np.allclose(at.tile_rot[:, 0], start.tile_rot[:, 0], atol=1e-3)


def test_the_tile_is_laid_flat_at_the_spot(planned):
    policy, plans = planned
    flat, _, _ = policy.lean_pose(math.pi / 2)
    for *_, lay, _, _ in plans:
        laid = held(policy, lay.q[-1])
        assert np.linalg.norm(laid.tile_pos - flat) < 1e-3
        assert laid.tile_rot[2, 2] > math.cos(math.radians(1.0))


def test_the_tip_up_ends_leaning_stand_tilt_away_from_the_arm(planned):
    policy, plans = planned
    center, _, _ = policy.lean_pose(STAND_TILT)
    for *_, tip, _ in plans:
        tipped = held(policy, tip.q[-1])
        lean = math.acos(np.clip(tipped.tile_rot[2, 1], -1.0, 1.0))
        assert np.linalg.norm(tipped.tile_pos - center) < 2e-3
        assert abs(lean - STAND_TILT) < math.radians(2.0)
        assert np.allclose(tip.q[:, -1], GRIPPER_CLOSED)


def test_the_jaws_part_only_to_the_release_before_the_arm_leaves(planned):
    _, plans = planned
    for *_, leave in plans:
        names = [name for name, _ in leave.phases]
        assert names == ["release", "settle", "to zero", "home"]
        settle_end = leave.phases[1][1]
        assert np.allclose(leave.q[settle_end - 1, -1], GRIPPER_RELEASE)
        assert np.allclose(leave.q[-1], REST)
