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

"""Run where Newton is: the stand policy's episodes for environment 0's
first episodes, planned offline from the rest pose as the stand env starts
them, the tile following the gripper between each grasp and its let-go
(scripts/check_stand_tile.simulate)."""

import math

import numpy as np
import pytest

pytest.importorskip("newton")

from scipy.spatial.transform import Rotation

from mahjong_lab.layout import read_grasp, read_layout, read_reach, read_stand
from mahjong_lab.scripted.grasp import GRIPPER_CLOSED
from mahjong_lab.scripted.moves import Moves
from mahjong_lab.scripted.planning import policy_rng
from mahjong_lab.scripted.stand_policy import (
    GRIPPER_RELEASE,
    REST,
    STAND_TILT,
    StandPolicy,
    State,
)
from mahjong_lab.scripts.check_stand_tile import simulate
from mahjong_lab.tasks.common.sampling import episode_rng
from mahjong_lab.tasks.stand.sampling import sampler
from mahjong_lab.tasks.stand.spec import stand_spec

pytestmark = pytest.mark.sim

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
        release, leave = moves_list[-2:]
        assert [name for name, _ in release.phases] == ["release", "settle"]
        assert [name for name, _ in leave.phases] == ["to zero", "home"]
        assert np.allclose(release.q[-1, -1], GRIPPER_RELEASE)
        assert np.allclose(leave.q[-1], REST)


PLAIN = (
    ((132, 144.070223, 259.035241), (76, 60.202018, 116.551881), (92, 97.669481, 105.908917), (91, -49.318165, 91.204476), (81, -69.498017, 67.151055), (30, -32.371744, 18.076806), (81, -140.619122, 180.197297), (104, -132.586574, 276.943579),),
    ((116, 10.102261, 250.746777), (47, -42.974461, 76.938466), (81, -140.619222, 180.194216), (104, -132.586630, 276.947841),),
    ((126, 370.481048, 282.705558), (115, 65.520717, 177.970505), (81, -140.618082, 180.196129), (104, -132.585782, 276.942836),),
    ((115, 167.147950, 209.469457), (87, 184.849547, 126.808371), (148, 2.914364, 164.811653), (30, -32.371711, 18.077975), (81, -140.619078, 180.196219), (104, -132.586532, 276.942937),),
    ((122, 55.212546, 259.469106), (50, -40.396145, 68.187205), (81, -140.620439, 180.195006), (104, -132.587612, 276.947151),),
    ((108, 77.914566, 207.840186), (95, 178.911031, 144.768997), (148, 2.914291, 164.810383), (30, -32.371722, 18.078890), (81, -140.619093, 180.196646), (104, -132.586541, 276.944013),),
    ((126, 94.642657, 282.801321), (81, -30.565270, 106.104075), (84, -36.534531, 81.271585), (58, -52.080668, 46.731955), (81, -69.497959, 67.157599), (30, -32.371735, 18.075254), (81, -140.619113, 180.197554), (104, -132.586565, 276.943329),),
    ((132, -105.260937, 331.270004), (65, -107.289758, 88.200770), (85, -129.636292, 84.709199), (64, -65.484002, 60.544617), (81, -69.497849, 67.157342), (30, -32.371736, 18.076045), (81, -140.619081, 180.195774), (104, -132.586532, 276.944186),),
)  # fmt: skip
"""Each episode's segments as planned before the detour, vary and start
still options: steps, sum of q, sum of |qd|. The leave's two segments,
the release and the turn away, are taken as the one they were then."""
Q_TOLERANCE = 1e-3
QD_TOLERANCE = 0.05
"""Room for the float32 IK's rounding, which differs between platforms:
macOS planned the same steps as Linux, each sum off by up to 4e-4 and
0.011."""


def test_without_options_the_episodes_are_planned_as_before_them(planned):
    _, episodes = planned
    for (moves_list, _), pinned in zip(episodes, PLAIN, strict=True):
        release, leave = moves_list[-2:]
        moves_list = [*moves_list[:-2], Moves.join([(None, release), (None, leave)])]
        assert len(moves_list) == len(pinned)
        for moves, (steps, q, qd) in zip(moves_list, pinned, strict=True):
            assert len(moves.q) == steps
            assert math.isclose(float(moves.q.sum()), q, abs_tol=Q_TOLERANCE)
            assert math.isclose(float(np.abs(moves.qd).sum()), qd, abs_tol=QD_TOLERANCE)
