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

"""What every mahjong task shares: the control rate, how many tiles a pad
holds, the named face sets and how an episode can end.

Where each default comes from: src/mahjong_lab/docs/design.md, "Parameter
sources".
"""

CONTROL_HZ = 30
"""LeRobot's default fps, at which it records and runs policies."""
OUTCOMES = ("success", "pushed", "wrong_tile", "dropped", "time_out")
"""The termination terms of reach, tray, stand and rack; of two that end
an episode at once, the first is how it ended."""
MAX_TILES = 17
"""A Taiwanese mahjong winning hand: five melds and a pair, also the
dealer's starting hand. Laying tiles out holds up to 29 (sampling.py)."""
FACE_SETS: dict[str, tuple[str, ...]] = {
    "v0": (
        "characters_1",
        "characters_2",
        "characters_3",
        "dots_2",
        "bamboo_2",
        "dragon_red",
        "dragon_green",
    ),
    "twos": (
        "characters_2",
        "dots_2",
        "bamboo_2",
        "wind_east",
        "dragon_red",
        "dragon_green",
        "dragon_white",
    ),
    "shared": (
        "characters_2",
        "dots_2",
        "bamboo_2",
        "dragon_red",
        "dragon_green",
    ),
    "red": ("dragon_red",),
}
"""Named sets of faces a task may lay out instead of all 42. New data is
recorded on twos and red. twos: the Two of each numbered suit, East and the
three dragons, no flower or season. red: the Red Dragon alone, a single tile
to learn the tray task's motion on, the face never in doubt.

v0 and shared are kept only to rerun earlier results. v0: the seven of v0's
ReachRandom (archive/v0/src/env/lightbox), to compare v1 with its results;
five of them are in twos. shared: those five, to compare policies trained on
v0 and on twos on faces both have seen."""
