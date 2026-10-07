import numpy as np
import pytest

from env.mahjong.scripted.trajectory import (
    MIN_JERK_PEAK,
    held_direction,
    min_jerk,
    steps_for,
)

HZ = 30
Q0 = np.array([0.0, -1.5, 1.5, 0.0, 0.0, 0.0])
Q1 = np.array([0.3, -0.2, 0.9, 1.1, -0.4, -0.17])


def test_a_move_ends_where_it_was_going_and_at_rest():
    q, qd = min_jerk(Q0, Q1, steps_for(Q0, Q1, 2.0, HZ), HZ)

    assert np.allclose(q[-1], Q1)
    assert np.allclose(qd[-1], 0.0)


@pytest.mark.parametrize("peak", [0.5, 2.47, 4.94])
def test_no_joint_outruns_the_peak_speed(peak):
    steps = steps_for(Q0, Q1, peak, HZ)
    _, qd = min_jerk(Q0, Q1, steps, HZ)
    seconds = steps / HZ

    assert np.abs(qd).max() <= peak + 1e-9
    assert np.abs(Q1 - Q0).max() * MIN_JERK_PEAK / seconds <= peak + 1e-9


def test_a_stopped_joint_keeps_the_way_it_last_moved():
    before = np.array([1.0, -1.0, 0.0])

    assert held_direction(np.array([0.0, 0.2, 0.0]), before).tolist() == [
        1.0,
        1.0,
        0.0,
    ]
