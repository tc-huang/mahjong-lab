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

import numpy as np
import pytest

from mahjong_lab.scripted.trajectory import (
    MIN_JERK_PEAK,
    held_direction,
    min_jerk,
    steps_for,
)

HZ = 30
Q0 = np.array([0.0, -1.5, 1.5, 0.0, 0.0, 0.0])
Q1 = np.array([0.3, -0.2, 0.9, 1.1, -0.4, -0.17])
STRAIGHT = np.stack([Q0, Q1])
CURVED = Q0 + np.outer(np.linspace(0, 1, 101) ** 2, Q1 - Q0)
"""A path that starts slow and ends fast in progress, as a Cartesian line
can be in joint space."""


@pytest.mark.parametrize("path", [STRAIGHT, CURVED])
def test_a_move_ends_where_it_was_going_and_at_rest(path):
    q, qd, qdd = min_jerk(path, steps_for(path, 2.0, HZ), HZ)

    assert np.allclose(q[-1], path[-1])
    assert np.allclose(qd[-1], 0.0)
    assert np.allclose(qdd[-1], 0.0)


@pytest.mark.parametrize("path", [STRAIGHT, CURVED])
def test_the_velocities_and_accelerations_are_the_positions_rates(path):
    q, qd, qdd = min_jerk(path, 2000, HZ)

    assert np.allclose(np.gradient(q, 1 / HZ, axis=0)[1:-1], qd[1:-1], atol=2e-3)
    assert np.allclose(np.gradient(qd, 1 / HZ, axis=0)[1:-1], qdd[1:-1], atol=2e-2)


@pytest.mark.parametrize("path", [STRAIGHT, CURVED])
@pytest.mark.parametrize("peak", [0.5, 2.47, 4.94])
def test_no_joint_outruns_the_peak_speed(path, peak):
    _, qd, _ = min_jerk(path, steps_for(path, peak, HZ), HZ)

    assert np.abs(qd).max() <= peak + 1e-9


def test_a_straight_move_peaks_at_the_peak_speed():
    steps = steps_for(STRAIGHT, 2.47, HZ)

    assert np.abs(Q1 - Q0).max() * MIN_JERK_PEAK * HZ / steps <= 2.47 + 1e-9
    assert np.abs(Q1 - Q0).max() * MIN_JERK_PEAK * HZ / (steps - 1) > 2.47


def test_a_stopped_joint_keeps_the_way_it_last_moved():
    before = np.array([1.0, -1.0, 0.0])

    assert held_direction(np.array([0.0, 0.2, 0.0]), before).tolist() == [
        1.0,
        1.0,
        0.0,
    ]
