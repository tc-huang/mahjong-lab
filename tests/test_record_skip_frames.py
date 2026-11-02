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

"""record.py's --skip-frames: the frames dropped at each episode's start,
which the policy spends holding the arm still, 10 by default on the RTX
engines and 0 on Newton, for every task."""

import pytest

from mahjong_lab.scripts.record_args import parse_args


def skipped(physics: str, *flags: str) -> int:
    return parse_args(["--episodes", "1", "--physics", physics, *flags]).skip_frames


@pytest.mark.parametrize("task", ["tray", "stand", "rack", "stand_rack"])
def test_every_task_but_reach_skips_10_by_default_on_the_rtx_engines(task):
    assert skipped("ovphysx", "--task", task) == 10
    assert skipped("isaacsim_physx", "--task", task) == 10


def test_reach_skips_10_by_default_too():
    assert skipped("ovphysx", "--faces", "red") == 10


def test_newton_skips_none_by_default():
    assert skipped("newton_mjwarp", "--task", "tray") == 0


def test_a_number_given_is_kept_and_a_negative_one_refused():
    assert skipped("ovphysx", "--task", "tray", "--skip-frames", "3") == 3
    assert skipped("ovphysx", "--task", "tray", "--skip-frames", "0") == 0
    with pytest.raises(SystemExit):
        skipped("ovphysx", "--task", "tray", "--skip-frames", "-1")


def test_start_still_is_no_longer_a_flag():
    with pytest.raises(SystemExit):
        skipped("ovphysx", "--task", "tray", "--start-still")
