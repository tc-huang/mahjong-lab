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

from data.subtask_stages import SubtaskTracker, up_tilt_deg

OPEN, SHUT = 27.9, 0.5
STAND, RACK, PAD = 0.173, -0.187, 0.0


def tilted(degrees: float) -> np.ndarray:
    """xyzw of a tile turned this far about x from lying flat."""
    half = np.radians(degrees) / 2
    return np.array([np.sin(half), 0.0, 0.0, np.cos(half)])


@pytest.mark.parametrize("degrees", [0, 30, 70, 90, 150, 180])
def test_up_tilt_reads_face_up_and_down_alike(degrees):
    expected = degrees if degrees <= 90 else 180 - degrees
    assert up_tilt_deg(tilted(degrees)) == pytest.approx(expected, abs=1e-6)


def run(tracker, steps):
    """Feed (gripper, z, y, tilt) steps to a one-environment tracker; the
    stage after each."""
    return [
        int(tracker.update(*(np.array([v], float) for v in step))[0]) for step in steps
    ]


def test_a_regrasp_at_the_stand_spot_stays_in_standing():
    stages = run(
        SubtaskTracker(1),
        [
            (OPEN, 0.01, PAD, 0),
            (SHUT, 0.01, PAD, 0),  # closes on the tile
            (SHUT, 0.03, PAD, 0),  # lifts it: standing it up begins
            (OPEN, 0.01, STAND, 2),  # laid flat at the spot: still standing it
            (SHUT, 0.01, STAND, 2),
            (OPEN, 0.02, STAND, 70),  # left upright there
            (SHUT, 0.02, STAND, 70),
            (SHUT, 0.04, STAND, 70),  # picked up standing: to the rack
            (OPEN, 0.02, RACK, 90),  # released in the rack
        ],
    )
    assert stages == [0, 0, 1, 1, 1, 2, 2, 3, 4]


def test_a_dropped_tile_goes_back_to_picking_it_up():
    tracker = SubtaskTracker(1)
    assert run(tracker, [(SHUT, 0.01, PAD, 0), (SHUT, 0.03, PAD, 0)]) == [0, 1]
    assert run(tracker, [(OPEN, 0.01, PAD, 0)]) == [0]
    tracker.stage[:] = 3
    tracker.closed[:] = True
    assert run(tracker, [(OPEN, 0.02, STAND, 70)]) == [2]
    tracker.stage[:] = 3
    tracker.closed[:] = True
    assert run(tracker, [(OPEN, 0.01, PAD, 0)]) == [0]


def test_a_closed_gripper_that_lifts_nothing_stays_put():
    stages = run(SubtaskTracker(1), [(SHUT, 0.01, PAD, 0)] * 3)
    assert stages == [0, 0, 0]


def test_only_the_environments_going_advance_and_reset_clears_them():
    tracker = SubtaskTracker(2)
    both = np.array([True, True])
    tracker.update(np.full(2, SHUT), np.full(2, 0.01), np.zeros(2), np.zeros(2), both)
    stage = tracker.update(
        np.full(2, SHUT),
        np.full(2, 0.03),
        np.zeros(2),
        np.zeros(2),
        np.array([True, False]),
    )
    assert stage.tolist() == [1, 0]
    assert tracker.texts(["Two Dots", "East Wind"]) == [
        "stand the tile up at the stand spot",
        "pick up the East Wind tile",
    ]
    tracker.reset(np.array([0]))
    assert tracker.stage.tolist() == [0, 0]
