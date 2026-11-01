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

from analysis.analyze_tray import band, stage


def row(**kw):
    base = {
        "outcome": "time_out",
        "min_grasp_mm": 40.0,
        "max_lift_mm": 0.0,
        "min_pocket_mm_lifted": None,
        "final_lift_mm": 0.0,
    }
    return base | kw


def test_never_lifted_by_how_close_it_came():
    assert stage(row()) == "never within 15 mm of the tile"
    assert stage(row(min_grasp_mm=12.0)) == "reached within 15 mm, never lifted it"


def test_dropped_while_still_in_the_air():
    r = row(
        outcome="dropped",
        max_lift_mm=40.0,
        min_pocket_mm_lifted=150.0,
        final_lift_mm=30.0,
    )
    assert stage(r) == "lifted, held off-center, judged dropped in the air"


def test_released_over_the_pocket_unseated():
    r = row(
        outcome="dropped", max_lift_mm=40.0, min_pocket_mm_lifted=1.0, final_lift_mm=5.0
    )
    assert stage(r) == "lifted, released over the pocket, not seated"


def test_held_over_the_pocket_until_time_out():
    r = row(max_lift_mm=40.0, min_pocket_mm_lifted=2.0, final_lift_mm=5.0)
    assert stage(r) == "over the pocket, never let go or seated"


def test_terminal_outcomes_pass_through():
    assert stage(row(outcome="success")) == "success"
    assert stage(row(outcome="pushed")) == "pushed"


def test_bands():
    assert band(0.2) == "<0.24 m"
    assert band(0.25) == "0.24 to 0.28 m"
    assert band(0.3) == ">=0.28 m"
