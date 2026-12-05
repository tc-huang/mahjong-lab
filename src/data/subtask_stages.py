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

"""A StandRack episode's five subtasks, from the commanded gripper and the
target tile's pose: offline over a recorded episode (holds, lift) and
online, step by step, as the simulation runs (SubtaskTracker).

Both read the same signals and thresholds:

- a hold is a run of steps whose commanded gripper, in LeRobot's units
  (0 shut to 100 open), is below CLOSED: about 0 to 0.81 closed against 17.2
  half-open and 27.9 open in the recordings;
- a lift is the tile rising LIFT above its height at the hold's start.

Offline, data.subtask_annotations splits an episode at its first hold's
lift, the release of its second-to-last hold, its last hold's lift and that
hold's release. Online, a tracker cannot know which hold is the last, so it
reads the tile instead: a release counts as standing the tile up when the
tile is at the stand spot (y above STAND_Y) and upright (its axis more than
UPRIGHT_DEG off the vertical), as at every stand_release recorded (63 to 78
degrees, y 171 to 176 mm); earlier releases there lay it flat (0 to 5
degrees). A release in the rack (y below RACK_Y) ends the placing. Over the
recorded episodes the two agree on every frame
(tests/test_subtask_annotations.py checks a synthetic one; all 673,072
frames of mahjong_v1_stand_rack07_twos_ovphysx_detour_vary_off5 agreed).

Standard library and numpy only: serve.py imports this in Isaac Lab's
environment.
"""

import re

import numpy as np

CLOSED = 5.0
LIFT = 0.015
STAND_Y = 0.16
RACK_Y = -0.17
UPRIGHT_DEG = 45.0
TASK = re.compile(r"Put the (?P<name>.+) tile in the rack\.")
SUBTASKS = (
    "pick up the {name} tile",
    "stand the tile up at the stand spot",
    "pick up the standing tile",
    "put the tile in the rack",
    "return to the rest pose",
)


def holds(gripper: np.ndarray, closed: float = CLOSED) -> list[tuple[int, int]]:
    """The [start, end) frame intervals over which gripper is below closed;
    end is the first open frame, or len(gripper) for a hold to the end."""
    held = np.concatenate(([False], gripper < closed, [False]))
    edges = np.flatnonzero(np.diff(held.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def lift(height: np.ndarray, start: int, rise: float = LIFT) -> int | None:
    """The first frame from start on which height is rise above
    height[start], or None if it never is."""
    above = np.flatnonzero(height[start:] > height[start] + rise)
    return int(start + above[0]) if len(above) else None


def tile_name(task: str) -> str:
    """The tile name in a StandRack task string."""
    match = TASK.fullmatch(task)
    if match is None:
        raise ValueError(f"task {task!r} is not 'Put the <name> tile in the rack.'")
    return match["name"]


def up_tilt_deg(quat_xyzw: np.ndarray) -> np.ndarray:
    """(..., 4) tile orientations, xyzw, to the angle [deg] between the
    tile's thickness axis and the vertical, face up or down alike: 0 lying
    flat, 90 standing."""
    x, y = quat_xyzw[..., 0], quat_xyzw[..., 1]
    return np.degrees(np.arccos(np.clip(np.abs(1 - 2 * (x * x + y * y)), 0, 1)))


class SubtaskTracker:
    """Each environment's subtask, 0 to 4 in SUBTASKS, updated every step.

    0 to 1 when the tile rises LIFT during a hold; 1 to 2 when a hold ends
    with the tile upright at the stand spot (flat there stays 1, elsewhere,
    dropped, goes back to 0); 2 to 3 when it rises during a hold; 3 to 4 when
    a hold ends with the tile in the rack (upright at the stand spot goes back
    to 2, anywhere else to 0).
    """

    def __init__(self, num_envs: int):
        self.stage = np.zeros(num_envs, int)
        self.closed = np.zeros(num_envs, bool)
        self.start_z = np.zeros(num_envs)

    def reset(self, env_ids: np.ndarray | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.stage[ids] = 0
        self.closed[ids] = False
        self.start_z[ids] = 0.0

    def update(
        self,
        gripper: np.ndarray,
        z: np.ndarray,
        y: np.ndarray,
        tilt_deg: np.ndarray,
        going: np.ndarray | None = None,
    ) -> np.ndarray:
        """Advance on this step's commanded gripper (LeRobot units) and the
        tile's z, y [m] and up_tilt_deg; environments not going stay as
        they are. Returns the stages."""
        going = np.ones(len(self.stage), bool) if going is None else going
        closed = gripper < CLOSED
        closing = going & closed & ~self.closed
        opening = going & ~closed & self.closed
        self.start_z[closing] = z[closing]
        lifted = going & closed & (z > self.start_z + LIFT)
        upright_at_stand = (tilt_deg > UPRIGHT_DEG) & (y > STAND_Y)
        stage = self.stage.copy()
        stage[lifted & (self.stage == 0)] = 1
        stage[lifted & (self.stage == 2)] = 3
        released = opening & (self.stage == 1)
        stage[released & upright_at_stand] = 2
        stage[released & (y <= STAND_Y)] = 0
        released = opening & (self.stage == 3)
        stage[released] = np.where(
            y[released] < RACK_Y, 4, np.where(upright_at_stand[released], 2, 0)
        )
        self.stage = stage
        self.closed[going] = closed[going]
        return self.stage.copy()

    def texts(self, names: list[str]) -> list[str]:
        """Each environment's subtask, its tile named as names says."""
        return [
            SUBTASKS[s].format(name=n) for s, n in zip(self.stage, names, strict=True)
        ]
