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

"""The pushes off the hover: how far they reach, and how their goals are laid
out in time."""

import numpy as np
import pytest

from mahjong_lab.scripted.perturbation import (
    ACROSS_MAX_M,
    CLEARANCE_M,
    LIFT_M,
    ROLL_MAX_RAD,
    PushRanges,
    draw_level_push,
    draw_push,
    held,
    tangents,
    timeline,
)
from mahjong_lab.scripted.trajectory import steps_for

UP = np.array([0.0, 0.0, 1.0])
HZ = 30
PEAK_SPEED = 2.0
HOVER = np.zeros(6)
PATH = np.linspace(HOVER, [0.0, 0.05, -0.05, 0.02, 0.1, 0.0], 12)


def draws(hover_height: float, n: int = 2000):
    rng = np.random.default_rng(0)
    return [draw_push(rng, UP, hover_height) for _ in range(n)]


@pytest.mark.parametrize("normal", [UP, np.array([0.6, 0.0, 0.8])])
def test_the_tangents_lie_across_the_face(normal):
    a, b = tangents(normal)

    np.testing.assert_allclose([a @ normal, b @ normal, a @ b], 0.0, atol=1e-12)
    np.testing.assert_allclose([np.linalg.norm(a), np.linalg.norm(b)], 1.0)


def test_pushes_stay_within_their_ranges():
    for push in draws(0.006):
        assert np.hypot(*push.offset[:2]) <= ACROSS_MAX_M + 1e-12
        assert LIFT_M[0] <= push.offset[2] <= LIFT_M[1]
        assert abs(push.roll) <= ROLL_MAX_RAD


def test_most_pushes_stay_within_half_a_face():
    across = np.array([np.hypot(*push.offset[:2]) for push in draws(0.006)])

    assert np.mean(across <= 0.011) > 0.85


def test_a_low_hover_is_lifted_to_the_clearance():
    hover_height = 0.003

    for push in draws(hover_height):
        assert hover_height + push.offset[2] >= CLEARANCE_M - 1e-12


def test_the_timeline_holds_then_goes_out_and_back_to_rest():
    push = draws(0.006, n=1)[0]

    q, qd, _ = timeline([push], [PATH], HOVER, PEAK_SPEED, HZ)

    settle = round(push.settle_s * HZ)
    np.testing.assert_array_equal(q[:settle], np.tile(HOVER, (settle, 1)))
    np.testing.assert_array_equal(qd[:settle], 0.0)
    np.testing.assert_allclose(q[-1], HOVER, atol=1e-12)
    np.testing.assert_allclose(qd[-1], 0.0, atol=1e-9)
    assert np.abs(q - HOVER).max(axis=0) == pytest.approx(np.abs(PATH[-1]))


def test_the_timeline_takes_each_push_its_drawn_time_at_least():
    pushes = draws(0.006, n=2)

    q, _, _ = timeline(pushes, [PATH, PATH], HOVER, PEAK_SPEED, HZ)

    least = steps_for(PATH, PEAK_SPEED, HZ)
    expected = sum(
        round(p.settle_s * HZ)
        + max(least, round(p.out_s * HZ))
        + round(p.hold_s * HZ)
        + max(least, round(p.back_s * HZ))
        for p in pushes
    )
    assert len(q) == expected


def test_no_joint_outruns_the_peak_speed():
    _, qd, _ = timeline(draws(0.006, n=2), [PATH, PATH], HOVER, PEAK_SPEED, HZ)

    assert np.abs(qd).max() <= PEAK_SPEED + 1e-9


def test_no_pushes_lay_out_nothing():
    q, qd, qdd = timeline([], [], HOVER, PEAK_SPEED, HZ)

    assert q.shape == qd.shape == qdd.shape == (0, len(HOVER))
    np.testing.assert_array_equal(held(HOVER, 0)[0], q)


def test_level_pushes_stay_within_their_ranges():
    R = PushRanges((1, 2), 0.008, 0.025, (0.0, 0.010), np.radians(3), np.radians(10))
    rng = np.random.default_rng(0)
    for _ in range(2000):
        push = draw_level_push(rng, R)
        across = np.linalg.norm(push.offset[:2])
        assert across <= R.across_max_m + 1e-12
        assert R.lift_m[0] <= push.offset[2] <= R.lift_m[1]
        assert abs(push.roll) <= R.roll_max_rad + 1e-12
