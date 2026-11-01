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

"""v1's tile USDs: one per face, wrapping the shared mahjong set's.

Each wrapper references assets/objects/mahjong/tiles/<face>.usda and changes
three things about its collider: a box in place of the rounded convex hull,
which sank through boxes under Newton's MuJoCo solver and is within the real
tile's 1 mm corner radius; no physics material, since the set's friction is
provisional, so the simulator's default applies; and MuJoCo contact
parameters, which only Newton's MuJoCo solver reads (PhysX ignores mjc:*).

The contact parameters keep a standing tile still. With MuJoCo's defaults a
tile standing on its 22 x 17 mm end, let go with any rocking, kept rocking
and creeping round about the vertical: given 0.5 rad/s about a horizontal
axis, it still rocked 1.6 mm deep 5 s later and turned 15 degrees in the
last 3 s. With CONTACT_SOLREF and CONTACT_CONDIM it settles within 0.4 mm and
does not turn.
"""

import json
from pathlib import Path

from pxr import Sdf, UsdPhysics

from .usd import ROOT, new_stage, reference_path, save

SET_DIR = ROOT / "assets/objects/mahjong"
CONTACT_SOLREF = (0.01, 1.0)
"""MuJoCo's solref, (time constant [s], damping ratio): half the default
0.02 s, still critically damped. MuJoCo asks for at least twice the time
step, 2 / 210 Hz = 9.5 ms; mixed with the other collider's default, a tile's
contact with the board, pad or jaws gets 0.015 s."""
CONTACT_CONDIM = 4
"""MuJoCo's condim: torsional friction on top of sliding friction, at
Newton's default coefficient of 5 mm. A face pressed evenly at mu = 1 resists
turning with a lever of its mean radius, 7.5 mm for a standing tile's end
and 9.8 mm for its face, so the default resists less than the real tile.
Each contact takes one more constraint row: with 17 tiles out, 1,495 rows,
which PhysicsCfg's njmax holds."""


def manifest_tiles() -> list[dict]:
    """The set's faces, in its manifest's order: each with its asset "id" and
    the "count" of its tiles in a full set."""
    return json.loads((SET_DIR / "manifest.json").read_text())["tiles"]


def tile_size() -> tuple[float, float, float]:
    """Width (x), height (y) and thickness (z) of a tile, in meters; the face
    is its +z side, the glyph's top toward +y."""
    mm = json.loads((SET_DIR / "metadata.json").read_text())["dimensions_mm_xyz"]
    return tuple(v / 1000 for v in mm)


def write_tile(path: Path, face_id: str) -> None:
    stage = new_stage(path, "Mahjong")
    stage.GetDefaultPrim().GetReferences().AddReference(
        reference_path(SET_DIR / "tiles" / f"{face_id}.usda", path)
    )
    collision = stage.OverridePrim("/Mahjong/Collision")
    collision.CreateAttribute(
        "physics:approximation", Sdf.ValueTypeNames.Token, custom=False
    ).Set(UsdPhysics.Tokens.boundingCube)
    collision.CreateRelationship("material:binding:physics", custom=False).SetTargets(
        []
    )
    collision.CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set(
        list(CONTACT_SOLREF)
    )
    collision.CreateAttribute("mjc:condim", Sdf.ValueTypeNames.Int).Set(CONTACT_CONDIM)
    save(stage)
