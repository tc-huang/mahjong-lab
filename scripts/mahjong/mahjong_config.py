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

"""Shared production palette, inventory and photo-derived crop coordinates.

Artwork coordinates adapt Cangjie6's Mahjong_eg_TW.jpg, CC-BY-SA-4.0.
See assets/objects/mahjong/ARTWORK_NOTICE.md.
"""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "assets/objects/mahjong"
RECESS_CACHE = REPO / "build/mahjong/recess_meshes"
FACE = "#F3F3F1"
BACK = "#6A8F50"
RED = "#A12A33"
GREEN = "#354F30"
BLACK = "#171D1B"
# The tile's size, 29 x 22 x 17 mm (assets/objects/mahjong/README.md): a 5 mm
# white face layer on a 12 mm green back. The recess pipeline is fixed at it.
WIDTH_MM = 22.0
HEIGHT_MM = 29.0
WHITE_MM = 5.0
GREEN_MM = 12.0
NUMBERS = "一二三四五六七八九"

# Coordinates use the 1824 x 1368 inspection view, ordered UL, LL, LR, UR.
APPROVED_QUADS = {
    "dragon_red": ((819, 828), (818, 1087), (1009, 1087), (1008, 828)),
    "dragon_green": ((1021, 828), (1021, 1087), (1210, 1087), (1210, 828)),
    "characters_5": ((817, 554), (817, 812), (1007, 812), (1007, 554)),
    "wind_east": ((8, 829), (7, 1086), (195, 1086), (195, 829)),
}


def tile_definitions():
    """Return 42 unique faces with the 144-tile Taiwanese multiplicities."""
    tiles = []
    for suit, label in (("characters", "萬"), ("dots", "筒"), ("bamboo", "索")):
        for number in range(1, 10):
            tiles.append(
                {
                    "id": f"{suit}_{number}",
                    "label": f"{NUMBERS[number - 1]}{label}",
                    "suit": suit,
                    "number": number,
                    "count": 4,
                }
            )
    for key, label in (
        ("east", "東"),
        ("south", "南"),
        ("west", "西"),
        ("north", "北"),
    ):
        tiles.append({"id": f"wind_{key}", "label": label, "suit": "wind", "count": 4})
    for key, label in (("red", "中"), ("green", "發"), ("white", "白")):
        tiles.append(
            {"id": f"dragon_{key}", "label": label, "suit": "dragon", "count": 4}
        )
    for suit, names in (
        (
            "flower",
            (
                ("plum", "梅"),
                ("orchid", "蘭"),
                ("chrysanthemum", "菊"),
                ("bamboo", "竹"),
            ),
        ),
        (
            "season",
            (("spring", "春"), ("summer", "夏"), ("autumn", "秋"), ("winter", "冬")),
        ),
    ):
        for number, (key, label) in enumerate(names, 1):
            tiles.append(
                {
                    "id": f"{suit}_{key}",
                    "label": label,
                    "suit": suit,
                    "number": number,
                    "count": 1,
                }
            )
    return tiles
