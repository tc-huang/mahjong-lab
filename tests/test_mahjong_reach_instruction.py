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

import pytest

from mahjong_lab.tasks.reach.instruction import instruction


@pytest.mark.parametrize(
    ("face_id", "sentence"),
    [
        ("dots_2", "Point at the Two Dots tile."),
        ("flower_bamboo", "Point at the Bamboo Flower tile."),
        ("dragon_red", "Point at the Red Dragon tile."),
    ],
)
def test_the_instruction_names_the_face(face_id, sentence):
    assert instruction(face_id) == sentence
