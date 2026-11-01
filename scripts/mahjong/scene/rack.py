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

"""v1's rack: v0's rack lengthened to seven slots, fixed off the pad's -y side.

The wrapper references assets/objects/rack/rack7.usda (scripts/lightbox/
build_rack.py --slots 7 --name rack7) and changes one thing, as tray.py does
for the tray: no physics material, so the simulator's default friction
applies as on the tiles, the jaws and the tray. v0's PLA friction was fitted
against v0's tiles and jaws, which v1 dropped for the defaults; kept on the
rack alone, a tile would slide down the groove's floor and along it to the
stop otherwise than it slides everywhere else. Unlike the tray it needs no
hidden backing: the groove's floor boxes already reach 8 mm below the floor,
through the rack's underside into the box's base board, and a backing would
not stop MuJoCo-Warp's sinking anyway (tray.py). It stays a static collider.
"""

from pathlib import Path

from pxr import Gf, Usd, UsdPhysics

from .usd import ROOT, new_stage, reference_path, save

RACK_USD = ROOT / "assets/objects/rack/rack7.usda"
# Placed as the owner decided on 2026-10-11 (src/mahjong_lab/docs/
# rack_zh_hant.md, "牌架"): square to front_cam, turned half a turn about +z
# from its own frame, so the back wall faces the arm, the 5 mm lip the pad,
# and a tile leaning on the back wall shows its glyph to front_cam. The stop,
# its own +y, is at the outer end, front_cam's left; the open end is this
# near the pad's center line. Its center is this far out from the
# shoulder_pan axis. Nearer the center line, a glyph facing front_cam would
# need wrist_roll past its ±150°.
CENTER_FROM_PAN_X = 0.080
INNER_END_Y = -0.040
# (x, y, z, w): half a turn about +z.
ROT = (0.0, 0.0, 1.0, 0.0)


def spec() -> dict:
    """The rack's tile_rack customData: groove, floor, stop, slots."""
    stage = Usd.Stage.Open(str(RACK_USD))
    return {
        key: list(value) if isinstance(value, Gf.Vec2d | Gf.Vec3d) else value
        for key, value in stage.GetDefaultPrim().GetCustomDataByKey("tile_rack").items()
    }


def outer_size() -> tuple[float, float, float]:
    """The rack's bounding box in its own frame, x, y and z, from its visual
    mesh: its box colliders, turned to follow the floor's slope, reach below
    its underside and past its lip."""
    stage = Usd.Stage.Open(str(RACK_USD))
    points = stage.GetPrimAtPath("/Rack/Visual").GetAttribute("points").Get()
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    # The points are float32: to 0.1 um, which drops their rounding.
    return tuple(round(hi[i] - lo[i], 7) for i in range(3))


def rack_position(pan_axis_xy: tuple[float, float], table_top: float) -> Gf.Vec3d:
    """The center of the rack's underside, on the box's base board. The
    bounding box is centered on it in the rack's frame, so turned half a
    turn, it is still the bounding box's center."""
    _, size_y, _ = outer_size()
    return Gf.Vec3d(
        pan_axis_xy[0] + CENTER_FROM_PAN_X, INNER_END_Y - size_y / 2, table_top
    )


def write_rack(path: Path) -> int:
    """Writes the wrapper; returns how many colliders lost their material."""
    stage = new_stage(path, "Rack")
    stage.GetDefaultPrim().GetReferences().AddReference(reference_path(RACK_USD, path))
    unbound = 0
    for prim in Usd.PrimRange(stage.GetDefaultPrim()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            stage.OverridePrim(prim.GetPath()).CreateRelationship(
                "material:binding:physics", custom=False
            ).SetTargets([])
            unbound += 1
    save(stage)
    return unbound


def layout(position: Gf.Vec3d) -> dict:
    return {
        "usd": "rack.usda",
        "pos": list(position),
        "rot": list(ROT),
        "size_m": list(outer_size()),
        "groove": spec(),
    }
