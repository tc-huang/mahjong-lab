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

"""v1's tray: v0's rectangular pocket tray, fixed between the arm and the pad.

The wrapper references assets/objects/tray/tray_rect_5x3mm.usda and changes
two things: no physics material, so the simulator's default friction applies
as on the tiles and the jaws; and a hidden box backing the pocket's floor,
as the pad's backs the pad. Under MuJoCo-Warp a tile resting in the pocket
holds still, but one the jaws touch while it rests there sinks through the
floor, the backing and the box's base board alike: a known, unresolved
MuJoCo-Warp problem that the backing does not stop (src/mahjong_lab/docs/
tray.md, "Tray limitations"). Placing tiles in the tray is judged under
PhysX.

tray_kinematic.usda references the wrapper and makes it one kinematic rigid
body, for an env that moves the tray per episode (domain randomization):
Isaac Lab moves only rigid bodies, and a kinematic one stays where it is
put. The fixed tray stays a static collider.
"""

from pathlib import Path

from pxr import Gf, Usd, UsdPhysics

from .usd import ROOT, add_hidden_collider, new_stage, reference_path, save

TRAY_USD = ROOT / "assets/objects/tray/tray_rect_5x3mm.usda"
# Between the arm and the pad, square to the box, as the owner chose: its
# +y side, the arm's left, in line with the pad's, and this far short of the
# pad's near edge, closer than v0's 1.6 cm. front_cam sees all of it with 22
# px to spare above, and the jaws at rest, on the arm's center line, do not
# hide it. The pocket's long axis is the tray's x, toward the box's back
# wall.
GAP_TO_PAD = 0.01
# As thick as the pad's backing (pad.py BACKING_DEPTH).
BACKING_DEPTH = 0.05


def spec() -> dict:
    """The tray's tile_tray customData: pocket, seated height, tilt limit."""
    stage = Usd.Stage.Open(str(TRAY_USD))
    return dict(stage.GetDefaultPrim().GetCustomDataByKey("tile_tray"))


def outer_size() -> tuple[float, float, float]:
    """The tray's bounding box, x, y and z, from its colliders."""
    stage = Usd.Stage.Open(str(TRAY_USD))
    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3
    for prim in Usd.PrimRange(stage.GetDefaultPrim()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        for point in prim.GetAttribute("points").Get():
            lo = [min(a, b) for a, b in zip(lo, point, strict=True)]
            hi = [max(a, b) for a, b in zip(hi, point, strict=True)]
    return (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])


def tray_position(
    pad_center: Gf.Vec3d, pad_size: tuple[float, float, float], table_top: float
) -> Gf.Vec3d:
    """The center of the tray's underside, on the box's base board."""
    size_x, size_y, _ = outer_size()
    return Gf.Vec3d(
        pad_center[0] - pad_size[0] / 2 - GAP_TO_PAD - size_x / 2,
        pad_center[1] + pad_size[1] / 2 - size_y / 2,
        table_top,
    )


def write_tray(path: Path) -> int:
    """Writes the wrapper; returns how many colliders lost their material."""
    stage = new_stage(path, "Tray")
    stage.GetDefaultPrim().GetReferences().AddReference(reference_path(TRAY_USD, path))
    unbound = 0
    for prim in Usd.PrimRange(stage.GetDefaultPrim()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            stage.OverridePrim(prim.GetPath()).CreateRelationship(
                "material:binding:physics", custom=False
            ).SetTargets([])
            unbound += 1
    floor = spec()["floor_m"]
    pocket_x, pocket_y = spec()["pocket"]["size_m"]
    add_hidden_collider(
        stage,
        "/Tray/Backing",
        (0.0, 0.0, floor - BACKING_DEPTH / 2),
        (pocket_x, pocket_y, BACKING_DEPTH),
    )
    save(stage)
    return unbound


def layout(position: Gf.Vec3d) -> dict:
    data = spec()
    size = outer_size()
    return {
        "usd": "tray.usda",
        "pos": list(position),
        "rot": [0.0, 0.0, 0.0, 1.0],
        "size_m": list(size),
        "pocket_size_m": list(data["pocket"]["size_m"]),
        "seated_tile_center_z_m": data["seated_tile_center_z_m"],
        "seated_height_tolerance_m": data["seated_height_tolerance_m"],
        "max_tilt_deg": data["max_tilt_deg"],
    }


def write_kinematic_tray(path: Path, tray: Path) -> None:
    """Writes tray_kinematic.usda at path, referencing the wrapper at tray."""
    stage = new_stage(path, "Tray")
    root = stage.GetDefaultPrim()
    root.GetReferences().AddReference(reference_path(tray, path))
    body = UsdPhysics.RigidBodyAPI.Apply(root)
    body.CreateKinematicEnabledAttr(True)
    save(stage)
