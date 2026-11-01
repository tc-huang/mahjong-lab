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

from analysis.reach_eval_summary import pointing, where


def row(**kw):
    base = {
        "target": "dots_1",
        "outcome": "time_out",
        "final_target_mm": 30.0,
        "final_height_mm": 20.0,
        "nearest_is_target": False,
        "nearest_mm": 30.0,
        "pointed_steps": {},
        "most_pointed_face": None,
        "first_settled_face": None,
        "longest_over_steps": 0,
        "faces": ["dots_1", "dots_2", "dots_3", "dots_4"],
    }
    return base | kw


def test_where_a_time_out_ended():
    assert where(row(final_target_mm=5.0, final_height_mm=3.0)) == "over target"
    assert where(row(nearest_mm=8.0, final_height_mm=3.0)) == "over another tile"
    assert where(row(final_target_mm=5.0, final_height_mm=12.0)) == "away"


def test_pointing_counts_only_episodes_that_pointed_or_settled():
    went = row(
        pointed_steps={"dots_1": 40, "dots_2": 5},
        most_pointed_face="dots_1",
        first_settled_face="dots_2",
        longest_over_steps=31,
    )
    wrong = row(
        pointed_steps={"dots_3": 20},
        most_pointed_face="dots_3",
        first_settled_face="dots_3",
    )
    lines = pointing([went, wrong, row()])
    assert lines == [
        "target identification (chance 25%):",
        "  tile pointed at the most steps is the target: 1/2",
        "  first tile settled on is the target: 0/2",
        "  tip ever pointed at the target: 1/3",
        "  tip ever over the target's face in the band: 1/3",
        "  relaxed success: 1/3",
    ]


def test_a_push_is_no_relaxed_success():
    pushed = row(outcome="pushed", longest_over_steps=40)
    assert pointing([pushed])[-1] == "  relaxed success: 0/1"


def test_chance_is_left_out_without_the_pads_faces():
    old = row()
    del old["faces"]
    assert pointing([old])[0] == "target identification (chance unknown):"
