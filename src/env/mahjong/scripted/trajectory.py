"""Joint-space minimum-jerk moves, one sample per control step."""

import math

import numpy as np

MIN_JERK_PEAK = 15 / 8
"""A minimum-jerk move's peak speed over its mean speed."""


def steps_for(q0: np.ndarray, q1: np.ndarray, peak_speed: float, hz: float) -> int:
    """Control steps for a minimum-jerk move from q0 to q1, (joints,), whose
    fastest joint peaks at peak_speed [rad/s]; at least one."""
    seconds = MIN_JERK_PEAK * float(np.abs(q1 - q0).max()) / peak_speed
    return max(1, math.ceil(seconds * hz))


def min_jerk(
    q0: np.ndarray, q1: np.ndarray, steps: int, hz: float
) -> tuple[np.ndarray, np.ndarray]:
    """Positions and velocities, (steps, joints), at the end of each step of
    a minimum-jerk move from q0 to q1, (joints,)."""
    tau = np.arange(1, steps + 1)[:, None] / steps
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    ds = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) * hz / steps
    return q0 + (q1 - q0) * s, (q1 - q0) * ds


def held_direction(qd: np.ndarray, before: np.ndarray) -> np.ndarray:
    """Each joint's direction of motion, -1, 0 or 1, keeping the one
    before where qd is zero."""
    return np.where(qd != 0, np.sign(qd), before)
