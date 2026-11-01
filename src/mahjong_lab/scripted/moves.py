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

"""What the pick-and-place policies, the tray's, the stand's and the
rack's, plan with alike: Moves, the joint-space samples a plan is made of,
held, joined and blended; how fast a straight move goes near the tiles,
along a line planning.LINE_STEP lays out; how long the jaws take to close
on a tile and hold it before the lift; and the detours off a hover, drawn
as the tray policy's pushes are (scripted.perturbation). Points are in the
arm's frame."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mahjong_lab.scripted.grasp import Clear
from mahjong_lab.scripted.kinematics import FLOAT_TOLERANCE, ArmKinematics
from mahjong_lab.scripted.perturbation import PushRanges, draw_level_push
from mahjong_lab.scripted.planning import JUMP_RAD, LINE_STEP, PUSH_DRAWS, ROLL
from mahjong_lab.scripted.trajectory import min_jerk
from mahjong_lab.tasks.common.spec import CONTROL_HZ

APPROACH_SPEED = 0.05
"""v0's [m/s]: the mean speed of a straight move near the tiles."""
APPROACH_SPEED_RANGE = (0.035, 0.07)
"""Of a varying policy: the descent's mean speed [m/s], drawn per pick,
around APPROACH_SPEED."""
PICK_HOVER_RANGE = (0.025, 0.055)
"""Of a varying policy: how far back along the fingers from the grasp the
descent starts, drawn per pick, around PICK_HOVER."""
CLOSE_S = 0.4
"""v0's: how long the jaws take to close on the tile."""
GRIP_S = 0.2
"""v0's: how long the closed jaws hold still before the lift."""
LIFTED_S = 0.3
"""How long the lifted tile is held still before the place is planned, as
v0's 0.2 s after the lift, rounded up for the tile to stop swinging."""
BLEND_FRACTION = 0.3
"""Of a varying policy: how much of the shorter of two moves the next one
starts before the first ends."""


DISTINCT_RAD = 0.01
"""How far apart two poses' joints have to be [rad] for both lines to be
tried: SEEDS starts land on a few configurations, each many times over, and
where one line fails its near copies fail too, each after solving its points
one by one."""
PICK_PUSHES = PushRanges(
    pushes=(1, 2),
    across_sigma_m=0.008,
    across_max_m=0.025,
    lift_m=(0.0, 0.010),
    roll_sigma_rad=math.radians(3),
    roll_max_rad=math.radians(10),
)
"""Pushes off the hover before the grasp, by how far learned policies
missed in closed loop: pi0.5 brought the grasp point within 15 to 20 mm of
the tile at the median, ACT's failed grasps 10 to 14 mm
(experiments/mahjong/v1_act_tray01_red_zh_hant.md); wrist_roll as the reach
policy's, the joint ACT erred on most."""
PLACE_PUSHES = PushRanges(
    pushes=(0, 1),
    across_sigma_m=0.004,
    across_max_m=0.010,
    lift_m=(0.0, 0.005),
    roll_sigma_rad=math.radians(3),
    roll_max_rad=math.radians(8),
)
"""Pushes off the hover over the pocket, which is 3 to 5 mm wider than the
tile on each side."""
PICK_DETOUR_P = 0.7
"""Of the picks, how many a detouring policy approaches off the hover, by
PICK_PUSHES; the rest go to the hover itself, so the direct way stays the
most common."""
PLACE_DETOUR_P = 0.5
"""Of the places, how many a detouring policy approaches off the hover over
the pocket, by PLACE_PUSHES."""


@dataclass
class Moves:
    """Joint-space samples, one per control step, (steps, joints) each."""

    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray
    phases: tuple[tuple[str, int], ...] = ()
    """Each named part's name and the step it ends before."""

    @staticmethod
    def blend(
        first: "Moves", then: "Moves", fraction: float = BLEND_FRACTION
    ) -> "Moves":
        """first, then then started fraction of the shorter of the two
        before first ends: then's moves, from where it starts, which is
        where first ends, are added onto first's, so the arm does not stop
        between them (minimum-jerk moves superposed). first's last part
        ends where then starts; then's parts keep their lengths."""
        overlap = int(fraction * min(len(first.q), len(then.q)))
        start = len(first.q) - overlap
        n = start + len(then.q)
        q = np.concatenate([first.q, np.repeat(first.q[-1:], n - len(first.q), 0)])
        qd = np.concatenate([first.qd, np.zeros((n - len(first.q), first.q.shape[1]))])
        qdd = np.concatenate(
            [first.qdd, np.zeros((n - len(first.q), first.q.shape[1]))]
        )
        q[start:] += then.q - first.q[-1]
        qd[start:] += then.qd
        qdd[start:] += then.qdd
        phases = tuple((name, min(end, start)) for name, end in first.phases)
        phases += tuple((name, end + start) for name, end in then.phases)
        return Moves(q, qd, qdd, phases)

    @staticmethod
    def join(parts: Sequence[tuple[str | None, "Moves"]]) -> "Moves":
        """parts one after another, each named; a part named None keeps
        its own parts' names."""
        ends = np.cumsum([len(m.q) for _, m in parts])
        phases: list[tuple[str, int]] = []
        for (name, m), end in zip(parts, ends, strict=True):
            if name is None:
                phases += [(p, int(end - len(m.q) + e)) for p, e in m.phases]
            else:
                phases.append((name, int(end)))
        return Moves(
            q=np.concatenate([m.q for _, m in parts]),
            qd=np.concatenate([m.qd for _, m in parts]),
            qdd=np.concatenate([m.qdd for _, m in parts]),
            phases=tuple(phases),
        )


def distinct(q: np.ndarray, index: np.ndarray) -> list[int]:
    """Of poses q, (n, joints), the index of each that is DISTINCT_RAD or
    more from every one before it, in order."""
    kept: list[int] = []
    for i in range(len(q)):
        if all(np.abs(q[i] - q[j]).max() >= DISTINCT_RAD for j in kept):
            kept.append(i)
    return [int(index[i]) for i in kept]


def hold(q: np.ndarray, seconds: float, gripper: float | None = None) -> Moves:
    """q held for seconds, the gripper moving to gripper on a minimum-jerk
    profile if given."""
    steps = max(1, round(seconds * CONTROL_HZ))
    path = np.repeat(q[None], 2, axis=0)
    if gripper is not None:
        path[1, -1] = gripper
    return Moves(*min_jerk(path, steps, CONTROL_HZ))


def push_path(
    kinematics: ArmKinematics,
    clear: Clear,
    point: np.ndarray,
    q: np.ndarray,
    at: np.ndarray,
    tilt: float,
    across: np.ndarray,
    offset: np.ndarray,
    roll: float,
) -> np.ndarray | None:
    """Poses, (points, joints), from q, which puts point at at, (3,), moving
    it straight by offset, (3,), every LINE_STEP, the fingers leaning tilt as
    at the hover, the jaws across across, (3,), and wrist_roll turning by
    roll on the way, the jaws as in q; None if a pose fails, leaves the
    limits, turns a joint more than JUMP_RAD from its neighbor, is not clear
    or puts any collider below the tip lower than q does. The lean, not the
    hover's whole rotation, is kept: a five-joint arm leans only in its own
    vertical plane, which turns as the point moves sideways. Shared by the
    tray, stand and rack policies, whose picks detour alike."""
    k = kinematics
    n = max(2, math.ceil(round(np.linalg.norm(offset) / LINE_STEP, 6)) + 1)
    targets = at + np.linspace(0.0, 1.0, n)[:, None] * offset
    starts = np.tile(q, (n, 1)).astype(np.float32)
    path = None
    for flip in (False, True):
        solved, _, ok = k.solve_tilted(
            point, targets, np.full(n, tilt), np.tile(across, (n, 1)), starts, flip
        )
        solved = solved.astype(np.float64)
        steps = np.abs(np.diff(np.concatenate([q[None], solved]), axis=0))
        if ok.all() and steps[:, :-1].max() <= JUMP_RAD:
            path = solved
            break
    if path is None:
        return None
    path[0] = q
    path[:, -1] = q[-1]
    path[:, ROLL] += roll * np.linspace(0.0, 1.0, len(path))
    _, lowest = k.forward(np.concatenate([q[None], path]))
    within = np.all(
        (path >= k.lower - FLOAT_TOLERANCE) & (path <= k.upper + FLOAT_TOLERANCE)
    )
    if within and lowest[1:].min() >= lowest[0] - FLOAT_TOLERANCE:
        return path if clear(path).all() else None
    return None


def detour(
    kinematics: ArmKinematics,
    clear: Clear,
    rng: np.random.Generator,
    chance: float,
    ranges: PushRanges,
    point: np.ndarray,
    q: np.ndarray,
    at: np.ndarray,
    tilt: float,
    across: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """With probability chance, the poses, (points, joints), from the hover
    q, which puts point at at, (3,), out to where a push drawn by ranges
    takes it, the fingers leaning tilt with the jaws across across, and the
    push's offset and roll, (4,); None if not, or if no draw's line holds
    after PUSH_DRAWS."""
    if rng.random() >= chance:
        return None
    for _ in range(PUSH_DRAWS):
        push = draw_level_push(rng, ranges)
        path = push_path(
            kinematics, clear, point, q, at, tilt, across, push.offset, push.roll
        )
        if path is not None:
            return path, np.r_[push.offset, push.roll]
    return None
