"""Run where Newton is: the stand policy's episodes for environment 0's
first episodes, planned offline from the rest pose as the stand env starts
them, the tile following the gripper between each grasp and its let-go
(tools/check_stand_tile.simulate)."""

import math

import numpy as np
import pytest

pytest.importorskip("newton")

from scipy.spatial.transform import Rotation

from mahjong_lab.layout import read_grasp, read_layout, read_reach, read_stand
from mahjong_lab.scripted.grasp import GRIPPER_CLOSED
from mahjong_lab.scripted.reach_policy import policy_rng
from mahjong_lab.scripted.stand_policy import (
    GRIPPER_RELEASE,
    REST,
    STAND_TILT,
    StandPolicy,
    State,
)
from mahjong_lab.tasks.common.sampling import episode_rng
from mahjong_lab.tasks.stand.sampling import sampler
from mahjong_lab.tasks.stand.spec import stand_spec
from mahjong_lab.tools.check_stand_tile import simulate

EPISODES = 8
LAYOUT = read_layout()
SPEC = stand_spec(7, "twos")
ARM = np.array(LAYOUT.arm.pos)


@pytest.fixture(scope="module")
def planned():
    policy = StandPolicy(LAYOUT, SPEC.spot_from_pan_m, 1, coulomb=True)
    laying = sampler(SPEC, LAYOUT, read_reach(), read_grasp(), read_stand())
    center_z = LAYOUT.pad.top_z + LAYOUT.tile_size[2] / 2
    episodes = []
    for e in range(EPISODES):
        target = laying.sample(episode_rng(0, 0, e)).target
        start = State(
            q=REST.copy(),
            tile_pos=np.array([*target.xy, center_z]) - ARM,
            tile_rot=Rotation.from_euler("z", target.yaw).as_matrix(),
        )
        episodes.append(simulate(policy, policy_rng(0, 0, e), start))
    return policy, episodes


def by_name(moves_list, name):
    """The first segment holding a part called name."""
    return next(m for m in moves_list if any(n == name for n, _ in m.phases))


def held_tile(policy, q):
    origin, rotation = policy.kinematics.gripper_pose(q[None].astype(np.float32))
    return origin[0] + rotation[0].apply(policy.held), rotation[0].as_matrix()


def test_every_episode_is_planned_to_its_end(planned):
    _, episodes = planned
    assert [why for _, why in episodes] == [None] * EPISODES


def test_the_tile_is_laid_flat_at_the_spot_before_the_tip_up(planned):
    policy, episodes = planned
    flat, _, _ = policy.lean_pose(math.pi / 2, policy.pivot)
    for moves_list, _ in episodes:
        laid = by_name(moves_list, "lay down")
        center, rot = held_tile(policy, laid.q[-1])
        assert np.linalg.norm(center - flat) < 1e-3
        assert rot[2, 2] > math.cos(math.radians(1.0))


def test_the_tip_up_ends_leaning_stand_tilt_away_from_the_arm(planned):
    policy, episodes = planned
    center, _, _ = policy.lean_pose(STAND_TILT, policy.pivot)
    for moves_list, _ in episodes:
        tip = by_name(moves_list, "tip up")
        tipped, rot = held_tile(policy, tip.q[-1])
        lean = math.acos(np.clip(rot[2, 1], -1.0, 1.0))
        assert np.linalg.norm(tipped - center) < 2e-3
        assert abs(lean - STAND_TILT) < math.radians(2.0)
        assert np.allclose(tip.q[:, -1], GRIPPER_CLOSED)


def test_the_jaws_part_only_to_the_release_before_the_arm_leaves(planned):
    _, episodes = planned
    for moves_list, _ in episodes:
        leave = moves_list[-1]
        names = [name for name, _ in leave.phases]
        assert names == ["release", "settle", "to zero", "home"]
        settle_end = leave.phases[1][1]
        assert np.allclose(leave.q[settle_end - 1, -1], GRIPPER_RELEASE)
        assert np.allclose(leave.q[-1], REST)
