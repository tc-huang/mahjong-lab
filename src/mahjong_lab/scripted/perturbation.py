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

"""Pushes off the hover, for DART-style demonstrations (Laskey et al.,
"DART: Noise Injection for Robust Imitation Learning", CoRL 2017): while
the arm hovers over the target, its servos are sent goals that take the tip
a little off and back, and every step keeps the hover's own goal as its
label, so the demonstrations show the way back from where a policy drifts.

Only the hover is pushed: its label, one still pose, leads back from
anywhere, while the moves before it switch on time and would lead along a
path the arm was pushed off. A push moves the tip on a straight line out and
back, never below the hover; every face lies at the target face's height,
so with nothing of the arm below the tip, the arm touches no tile. The
ranges follow how far the real arm drifted before it left a tile
(experiments/mahjong/v1_pi05_real_first_test_zh_hant.md, 5.3), most pushes
smaller, as a policy that recovers is caught early.

This module draws the pushes and lays their goals out in time; ReachPolicy
and TrayPolicy solve their poses. The tray policy pushes its two hovers,
over the tile before the grasp and over the pocket before the place, each a
still pose its label leads back to, by the ranges of a PushRanges, level
pushes as the pad and the pocket are level. The detours of the tray,
stand and rack policies (moves.detour) draw level pushes too, the approach
coming in to the hover from where one takes the tip.
"""

import math
from dataclasses import dataclass

import numpy as np

from mahjong_lab.scripted.trajectory import min_jerk, steps_for

PUSHES = (1, 2)
"""How many pushes a hover takes, uniformly."""
ACROSS_SIGMA_M = 0.006
ACROSS_MAX_M = 0.020
"""How far a push takes the tip across the face: half-normal, so most stay
within half a face's 22 mm width, and clipped near a whole one; the real
drift reached 3 to 29 mm."""
LIFT_M = (0.0, 0.010)
"""How far a push lifts the tip, uniformly; the real drift kept its height."""
CLEARANCE_M = 0.004
"""Least height of a pushed tip above the face, a millimetre over the
hover's least, for the arm falling behind a push."""
ROLL_SIGMA_RAD = math.radians(3)
ROLL_MAX_RAD = math.radians(10)
"""How far wrist_roll turns along a push: normal, clipped."""
SETTLE_S = (0.0, 0.5)
"""Held at the hover before each push."""
OUT_S = (0.4, 1.0)
HOLD_S = (0.0, 0.3)
BACK_S = (0.3, 0.6)
"""How long a push takes to go out, stays out and comes back."""


@dataclass(frozen=True)
class Push:
    offset: np.ndarray
    """(3,): where the push takes the tip, from the hover."""
    roll: float
    """How far wrist_roll turns on the way out [rad]."""
    settle_s: float
    out_s: float
    hold_s: float
    back_s: float


@dataclass(frozen=True)
class PushRanges:
    """How many pushes a hover takes and how far each goes, for a level
    hover: across in any horizontal direction, half-normal and clipped,
    lifted uniformly, never lowered; wrist_roll turned, normal and clipped.
    The timings are SETTLE_S, OUT_S, HOLD_S and BACK_S."""

    pushes: tuple[int, int]
    across_sigma_m: float
    across_max_m: float
    lift_m: tuple[float, float]
    roll_sigma_rad: float
    roll_max_rad: float


def draw_level_push(rng: np.random.Generator, ranges: PushRanges) -> Push:
    """A push off a level hover, by ranges."""
    across = min(abs(rng.normal(0.0, ranges.across_sigma_m)), ranges.across_max_m)
    angle = rng.uniform(0.0, 2 * math.pi)
    lift = rng.uniform(*ranges.lift_m)
    roll = float(
        np.clip(
            rng.normal(0.0, ranges.roll_sigma_rad),
            -ranges.roll_max_rad,
            ranges.roll_max_rad,
        )
    )
    return Push(
        offset=np.array([across * math.cos(angle), across * math.sin(angle), lift]),
        roll=roll,
        settle_s=rng.uniform(*SETTLE_S),
        out_s=rng.uniform(*OUT_S),
        hold_s=rng.uniform(*HOLD_S),
        back_s=rng.uniform(*BACK_S),
    )


@dataclass(frozen=True)
class Perturbation:
    """The goals of a plan's pushes, from its step start on."""

    start: int
    q: np.ndarray
    """(steps, joints): where the pushes take the arm at the end of each step."""
    qd: np.ndarray
    qdd: np.ndarray

    @property
    def end(self) -> int:
        """The first step after the pushes."""
        return self.start + len(self.q)


def tangents(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors across a face whose unit normal is normal, (3,)."""
    helper = np.eye(3)[int(np.argmin(np.abs(normal)))]
    a = np.cross(normal, helper)
    a /= np.linalg.norm(a)
    return a, np.cross(normal, a)


def draw_push(
    rng: np.random.Generator, normal: np.ndarray, hover_height: float
) -> Push:
    """A push over a face whose unit normal is normal, (3,), the hover being
    hover_height above it."""
    a, b = tangents(normal)
    across = min(abs(rng.normal(0.0, ACROSS_SIGMA_M)), ACROSS_MAX_M)
    angle = rng.uniform(0.0, 2 * math.pi)
    lift = max(rng.uniform(*LIFT_M), CLEARANCE_M - hover_height)
    roll = float(np.clip(rng.normal(0.0, ROLL_SIGMA_RAD), -ROLL_MAX_RAD, ROLL_MAX_RAD))
    return Push(
        offset=across * (math.cos(angle) * a + math.sin(angle) * b) + lift * normal,
        roll=roll,
        settle_s=rng.uniform(*SETTLE_S),
        out_s=rng.uniform(*OUT_S),
        hold_s=rng.uniform(*HOLD_S),
        back_s=rng.uniform(*BACK_S),
    )


def held(q: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """q, (joints,), kept still for steps."""
    still = np.tile(q, (steps, 1))
    return still, np.zeros_like(still), np.zeros_like(still)


def timeline(
    pushes: list[Push],
    paths: list[np.ndarray],
    hover: np.ndarray,
    peak_speed: float,
    hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positions, velocities and accelerations, (steps, joints), through
    the pushes: each held at the hover pose, (joints,), out along its path,
    (points, joints) from the hover, held there and back, minimum-jerk moves
    no faster than peak_speed [rad/s]."""

    def steps(seconds: float) -> int:
        return round(seconds * hz)

    def move(path: np.ndarray, seconds: float):
        return min_jerk(path, max(steps_for(path, peak_speed, hz), steps(seconds)), hz)

    pieces = []
    for push, path in zip(pushes, paths, strict=True):
        pieces += [
            held(hover, steps(push.settle_s)),
            move(path, push.out_s),
            held(path[-1], steps(push.hold_s)),
            move(path[::-1], push.back_s),
        ]
    if not pieces:
        return held(hover, 0)
    q, qd, qdd = (np.concatenate(parts) for parts in zip(*pieces, strict=True))
    return q, qd, qdd
