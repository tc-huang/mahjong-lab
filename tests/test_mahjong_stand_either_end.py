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

"""Run where Newton is: the stand policy taking a tile by either end
(StandSpec.either_end_up), planned offline from the rest pose as the stand
env starts its episodes, for environment 0's first episodes of
Mahjong-StandRack7TwosFaces' layouts."""

import numpy as np
import pytest

pytest.importorskip("newton")

from scipy.spatial.transform import Rotation

from mahjong_lab.layout import read_grasp, read_layout, read_reach, read_stand
from mahjong_lab.scripted.planning import policy_rng
from mahjong_lab.scripted.policy import REST
from mahjong_lab.scripted.stand_policy import END_FOR_END, StandPolicy, State
from mahjong_lab.scripts.check_stand_tile import simulate
from mahjong_lab.tasks.common.sampling import episode_rng
from mahjong_lab.tasks.stand.sampling import sampler
from mahjong_lab.tasks.stand.spec import stand_spec

EPISODES = 16
LAYOUT = read_layout()
SPEC = stand_spec(7, "twos")
ARM = np.array(LAYOUT.arm.pos)
PAN = np.array(LAYOUT.pan_axis_xy)
WITHIN_M = 0.24
"""How near the pan axis every target was taken straight off the pad, of
640 layouts, the tile taken by either end."""


@pytest.fixture(scope="module")
def starts():
    laying = sampler(SPEC, LAYOUT, read_reach(), read_grasp(), read_stand())
    center_z = LAYOUT.pad.top_z + LAYOUT.tile_size[2] / 2
    out = []
    for e in range(EPISODES):
        target = laying.sample(episode_rng(0, 0, e)).target
        state = State(
            q=REST.copy(),
            tile_pos=np.array([*target.xy, center_z]) - ARM,
            tile_rot=Rotation.from_euler("z", target.yaw).as_matrix(),
        )
        out.append((e, state, float(np.hypot(*(np.array(target.xy) - PAN)))))
    return out


def policy(either_end_up: bool) -> StandPolicy:
    return StandPolicy(
        LAYOUT, SPEC.spot_from_pan_m, 1, coulomb=True, either_end_up=either_end_up
    )


def test_a_tile_turned_back_is_taken_by_its_other_end(starts):
    p = policy(either_end_up=True)
    turned = 0
    for e, state, radius in starts:
        if radius > WITHIN_M:
            continue
        p.start(0, policy_rng(0, 0, e), state)
        assert p.flipped[0] == p.turned_back(state)
        taken = p.oriented(0, state).tile_rot
        expected = state.tile_rot @ np.diag([-1.0, -1.0, 1.0])
        assert np.allclose(taken, expected if p.flipped[0] else state.tile_rot)
        assert not p.turned_back(p.oriented(0, state))
        turned += int(p.flipped[0])
    assert 0 < turned


@pytest.mark.sim
def test_without_either_end_up_no_tile_is_turned(starts):
    p = policy(either_end_up=False)
    for e, state, _ in starts:
        p.start(0, policy_rng(0, 0, e), state)
        assert not p.flipped[0]


def test_within_reach_every_target_is_taken_straight_off_the_pad(starts):
    p = policy(either_end_up=True)
    near = [(e, state) for e, state, radius in starts if radius <= WITHIN_M]
    assert near
    for e, state in near:
        p.start(0, policy_rng(0, 0, e), state)
        assert p.picks[0] is not None and p.picks[0].stand_grasp, e


@pytest.mark.sim
def test_a_far_target_either_end_reaches_is_taken_straight_off_the_pad(starts):
    p = policy(either_end_up=True)
    far = [(e, state) for e, state, radius in starts if radius > WITHIN_M]
    assert far
    for e, state in far:
        ends = [state, State(state.q, state.tile_pos, state.tile_rot * END_FOR_END)]
        reach = any(
            p.stand_grasp(policy_rng(0, 0, e), end, p.pad_clear) is not None
            for end in ends
        )
        p.start(0, policy_rng(0, 0, e), state)
        assert p.picks[0] is not None and p.picks[0].stand_grasp == reach, e


@pytest.mark.sim
def test_a_tile_taken_by_its_other_end_is_stood_to_the_end(starts):
    p = policy(either_end_up=True)
    turned = [(e, state) for e, state, radius in starts if p.turned_back(state)]
    for e, state in turned[:3]:
        _, why = simulate(p, policy_rng(0, 0, e), state)
        assert why is None, (e, why)
