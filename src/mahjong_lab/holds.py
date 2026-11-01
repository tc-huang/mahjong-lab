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

"""When a demonstration's goals hold still, and for how long: the one test
the datasets are checked by (src/data/hover_dwell.py --check) and the
acceptance runs measure their goals with (scripts/run_stand.py,
scripts/run_rack.py, scripts/check_rack.py), so that a run that passes records
a dataset that passes. Goals are in degrees, as the datasets' actions are:
an acceptance run converts its joint goals from radians first."""

import numpy as np

STILL_DEG = 1e-4
"""The most a goal changes [deg] over a step it holds."""
LIMIT_STEPS = 10
"""The longest hold a dataset may have: the actions a learned policy runs
between two predictions in evaluation (n_action_steps)."""


def still(goals: np.ndarray) -> np.ndarray:
    """(steps - 1,) bool: whether each step of goals, (steps, joints) [deg],
    changes no goal from the step before."""
    return np.abs(np.diff(goals, axis=0)).max(axis=1) < STILL_DEG


def longest_hold(goals: np.ndarray) -> tuple[int, int]:
    """Of goals, (steps, joints) [deg]: the most steps in a row over which
    no goal changes, but for the run that reaches the end, where the task
    is done and the arm rests, and the step that run starts from; (0, 0)
    for none."""
    held = still(goals)
    if held.any() and held[-1]:
        held = held[: len(held) - int(np.argmin(held[::-1]))]
    longest, at, run = 0, 0, 0
    for i, s in enumerate(held):
        run = run + 1 if s else 0
        if run > longest:
            longest, at = run, i - run + 1
    return longest, at
