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

"""Run where Newton is: a tray policy made to start still holds the arm where
it starts for start_still_steps, then moves on the very next step, varying
or not; planned offline, as test_mahjong_tray_vary.py's."""

import numpy as np
import pytest

pytest.importorskip("newton")

from mahjong_lab.assets import SO101_JOINTS, SO101_REST_DEG
from mahjong_lab.layout import read_grasp, read_layout, read_reach
from mahjong_lab.scripted.planning import policy_rng
from mahjong_lab.scripted.tray_policy import TrayPolicy
from mahjong_lab.tasks.common.sampling import episode_rng
from mahjong_lab.tasks.tray.sampling import sampler
from mahjong_lab.tasks.tray.spec import tray_spec

STILL = 10
LAYOUT = read_layout()
REST = np.radians([SO101_REST_DEG[j] for j in SO101_JOINTS])
CENTER_Z = LAYOUT.pad.top_z + LAYOUT.tile_size[2] / 2


def target():
    laying = sampler(tray_spec(7, "twos"), LAYOUT, read_reach(), read_grasp())
    t = laying.sample(episode_rng(0, 0, 0)).target
    return np.array([*t.xy, CENTER_Z]) - np.array(LAYOUT.arm.pos), t.yaw


@pytest.mark.parametrize("vary", [False, True])
def test_the_arm_holds_still_then_moves_at_once(vary):
    center, yaw = target()
    still = TrayPolicy(
        LAYOUT, 1, coulomb=True, detour=True, vary=vary, start_still_steps=STILL
    )
    plain = TrayPolicy(LAYOUT, 1, coulomb=True, detour=True, vary=vary)
    held = still.reset(0, policy_rng(0, 0, 0), REST, center, yaw).pick
    moved = plain.reset(0, policy_rng(0, 0, 0), REST, center, yaw).pick
    assert held.phases[0] == ("start", STILL)
    np.testing.assert_allclose(held.q[:STILL], np.repeat(REST[None], STILL, 0))
    np.testing.assert_allclose(held.qd[:STILL], 0.0, atol=1e-12)
    # The plan after the hold is the plan without it, step for step.
    np.testing.assert_allclose(held.q[STILL:], moved.q)
    assert np.abs(held.q[STILL] - REST).max() > 0


def test_without_it_the_first_move_starts_the_plan():
    center, yaw = target()
    plan = TrayPolicy(LAYOUT, 1, coulomb=True).reset(
        0, policy_rng(0, 0, 0), REST, center, yaw
    )
    assert plan.pick.phases[0][0] == "approach"
