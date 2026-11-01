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

"""Minimum-jerk moves along joint-space paths, one sample per control step."""

import math

import numpy as np

MIN_JERK_PEAK = 15 / 8
"""A minimum-jerk move's peak rate of progress over its mean rate."""


def steps_for(path: np.ndarray, peak_speed: float, hz: float) -> int:
    """Control steps for a minimum-jerk move along path, (points, joints)
    evenly spaced in progress, so no joint outruns peak_speed [rad/s]; at
    least one."""
    rate = np.abs(np.diff(path, axis=0)).max() * (len(path) - 1)
    seconds = MIN_JERK_PEAK * float(rate) / peak_speed
    return max(1, math.ceil(seconds * hz))


def min_jerk(
    path: np.ndarray, steps: int, hz: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positions, velocities and accelerations, (steps, joints), at the end
    of each step of a minimum-jerk move along path, (points, joints) evenly
    spaced in progress from its first point to its last."""
    tau = np.arange(1, steps + 1) / steps
    rate = hz / steps
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    ds = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) * rate
    dds = (60 * tau - 180 * tau**2 + 120 * tau**3) * rate**2
    grid = np.linspace(0.0, 1.0, len(path))
    slope = np.gradient(path, grid, axis=0)
    bend = np.gradient(slope, grid, axis=0)

    def at(values: np.ndarray) -> np.ndarray:
        return np.column_stack([np.interp(s, grid, v) for v in values.T])

    q, dq, ddq = at(path), at(slope), at(bend)
    return q, dq * ds[:, None], ddq * ds[:, None] ** 2 + dq * dds[:, None]


def held_direction(qd: np.ndarray, before: np.ndarray) -> np.ndarray:
    """Each joint's direction of motion, -1, 0 or 1, keeping the one
    before where qd is zero."""
    return np.where(qd != 0, np.sign(qd), before)
