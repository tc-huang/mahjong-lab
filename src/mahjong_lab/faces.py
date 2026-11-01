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

"""The 42 faces of the Taiwanese mahjong set in assets/objects/mahjong.

Each face is read from the set's manifest.json, in its order, which is also
the face's index in observations. English names follow the World Mahjong
Organization's Mahjong Competition Rules: a suited tile is its rank and suit
("Two Dots"), an honor its direction or color and kind ("East Wind",
"Red Dragon"), a flower or season its name. The bamboo flower is
"Bamboo Flower", to keep it apart from the bamboo suit.
"""

import json
from dataclasses import dataclass
from functools import cache

from mahjong_lab.assets import ROOT

MANIFEST = ROOT / "assets/objects/mahjong/manifest.json"

RANKS = ("One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")
SUITED = {"characters": "Character", "dots": "Dot", "bamboo": "Bamboo"}
PLURALS = {"characters": "Characters", "dots": "Dots", "bamboo": "Bamboo"}
HONORS = {"wind": "Wind", "dragon": "Dragon"}
BONUS_NAMES = {"flower_bamboo": "Bamboo Flower"}


@dataclass(frozen=True)
class Face:
    """One face of the set."""

    id: str
    """The asset ID, e.g. "dots_2": the name of tiles/<id>.usda."""
    suit: str
    """characters, dots, bamboo, wind, dragon, flower or season."""
    rank: int | None
    """1 to 9 for a suited tile, 1 to 4 for a flower or season, else None."""
    label: str
    """The Chinese name, e.g. 二筒."""
    name: str
    """The English name, e.g. Two Dots."""
    count: int
    """How many tiles of this face a full set has."""


def english_name(face_id: str, suit: str, rank: int | None) -> str:
    """The face's English name by the Mahjong Competition Rules."""
    if suit in SUITED:
        assert rank is not None
        noun = SUITED[suit] if rank == 1 else PLURALS[suit]
        return f"{RANKS[rank - 1]} {noun}"
    kind = face_id.removeprefix(f"{suit}_")
    if suit in HONORS:
        return f"{kind.capitalize()} {HONORS[suit]}"
    return BONUS_NAMES.get(face_id, kind.capitalize())


@cache
def faces() -> tuple[Face, ...]:
    """Every face, in the manifest's order."""
    tiles = json.loads(MANIFEST.read_text())["tiles"]
    return tuple(
        Face(
            id=tile["id"],
            suit=tile["suit"],
            rank=tile.get("number"),
            label=tile["label"],
            name=english_name(tile["id"], tile["suit"], tile.get("number")),
            count=tile["count"],
        )
        for tile in tiles
    )


def face(face_id: str) -> Face:
    """The face of an asset ID."""
    return faces()[index(face_id)]


def index(face_id: str) -> int:
    """The face's position in faces(), its index in observations."""
    return _indices()[face_id]


@cache
def _indices() -> dict[str, int]:
    return {f.id: i for i, f in enumerate(faces())}
