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

# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["usd-core==25.11"]
# ///
"""Check the assets scripts/mahjong/build_scene.py wrote.

Usage:
    uv run scripts/mahjong/check_scene.py
"""

import json

from pxr import Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdUtils
from scene import arm, light_box, pad, parking, rack, tiles
from scene.usd import OUT_DIR

TOLERANCE = 1e-6


def physics_material(prim: Usd.Prim) -> str | None:
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
    return str(material.GetPath()) if material else None


def colliders(stage: Usd.Stage) -> list[Usd.Prim]:
    return [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]


def check_resolves(path) -> None:
    _, _, unresolved = UsdUtils.ComputeAllDependencies(str(path))
    assert not unresolved, f"{path.name}: unresolved {unresolved}"


def check_env() -> None:
    stage = Usd.Stage.Open(str(OUT_DIR / "env.usda"))
    for board in ("Base", "Back", "Left", "Right", "Top"):
        prim = stage.GetPrimAtPath(f"/Env/LightBox/{board}")
        assert prim.HasAPI(UsdPhysics.CollisionAPI), f"{board} does not collide"
    prims = list(stage.Traverse())
    assert not [p for p in prims if p.IsA(UsdPhysics.Scene)], (
        "env.usda has a physics scene"
    )
    assert not [p for p in prims if p.IsA(UsdLux.DomeLight)], (
        "env.usda has a dome light"
    )
    assert not [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)], (
        "env.usda has a rigid body"
    )
    assert stage.GetPrimAtPath("/Env/front_cam").IsA(UsdGeom.Camera)


def check_arm() -> None:
    stage = Usd.Stage.Open(str(OUT_DIR / "so101.usda"))
    simulator = stage.GetDefaultPrim().GetVariantSet("simulator")
    for variant in simulator.GetVariantNames():
        simulator.SetVariantSelection(variant)
        bound = {physics_material(p) for p in colliders(stage)}
        assert arm.JAW_MATERIAL not in bound, (
            f"{variant}: a collider keeps the jaws' friction"
        )
        assert "/so101/Physics/PhysicsMaterial" in bound, (
            f"{variant}: the links lost theirs"
        )
        markers = [
            str(p.GetPath())
            for p in stage.Traverse()
            if p.IsA(UsdGeom.Sphere) and not p.HasAPI(UsdPhysics.CollisionAPI)
        ]
        assert not markers, f"{variant}: frame markers still active: {markers}"


def check_tiles() -> None:
    for face in tiles.manifest_tiles():
        face_id = face["id"]
        path = OUT_DIR / "tiles" / f"{face_id}.usda"
        check_resolves(path)
        stage = Usd.Stage.Open(str(path))
        assert stage.GetDefaultPrim().HasAPI(UsdPhysics.RigidBodyAPI), face_id
        (collision,) = colliders(stage)
        approximation = (
            UsdPhysics.MeshCollisionAPI(collision).GetApproximationAttr().Get()
        )
        assert approximation == UsdPhysics.Tokens.boundingCube, (
            f"{face_id}: {approximation}"
        )
        assert physics_material(collision) is None, f"{face_id} has a physics material"
        solref = collision.GetAttribute("mjc:solref").Get()
        assert solref is not None and tuple(solref) == tiles.CONTACT_SOLREF, (
            f"{face_id}: solref {solref}"
        )
        condim = collision.GetAttribute("mjc:condim").Get()
        assert condim == tiles.CONTACT_CONDIM, f"{face_id}: condim {condim}"


def check_tray() -> None:
    path = OUT_DIR / "tray.usda"
    check_resolves(path)
    stage = Usd.Stage.Open(str(path))
    assert not stage.GetDefaultPrim().HasAPI(UsdPhysics.RigidBodyAPI), "tray moves"
    for collider in colliders(stage):
        assert physics_material(collider) is None, (
            f"{collider.GetPath()} has a material"
        )
    backing = stage.GetPrimAtPath("/Tray/Backing")
    assert backing.HasAPI(UsdPhysics.CollisionAPI), "the pocket floor has no backing"


def check_rack() -> None:
    path = OUT_DIR / "rack.usda"
    check_resolves(path)
    stage = Usd.Stage.Open(str(path))
    assert not stage.GetDefaultPrim().HasAPI(UsdPhysics.RigidBodyAPI), "rack moves"
    found = colliders(stage)
    assert found, "the rack does not collide"
    for collider in found:
        assert physics_material(collider) is None, (
            f"{collider.GetPath()} has a material"
        )
    groove = stage.GetDefaultPrim().GetCustomDataByKey("tile_rack")
    assert groove["slots"] == 7, f"{groove['slots']} slots"


def check_rack_layout(layout: dict) -> None:
    """The rack where the owner placed it: off the pad's -y side, square to
    front_cam, turned half a turn, its lip toward the pad."""
    entry = layout["rack"]
    assert entry["groove"] == rack.spec(), "the rack's groove is stale"
    assert entry["size_m"] == list(rack.outer_size()), "the rack's size is stale"
    assert entry["rot"] == list(rack.ROT)
    pan_x, _ = layout["pan_axis_xy_m"]
    x, y, z = entry["pos"]
    size_x, size_y, _ = entry["size_m"]
    assert abs(x - pan_x - rack.CENTER_FROM_PAN_X) < TOLERANCE
    assert abs(z - light_box.TABLE_TOP) < TOLERANCE
    # Turned, the rack's +y, the stop's end, is the scene's -y.
    inner, outer = y + size_y / 2, y - size_y / 2
    assert abs(inner - rack.INNER_END_Y) < TOLERANCE, f"inner end at {inner}"
    center_x, _ = layout["pad"]["center_xy_m"]
    pad_x, _ = layout["pad"]["size_xy_m"]
    assert x + size_x / 2 < center_x - pad_x / 2, "the rack's lip reaches the pad"
    assert abs(outer) < light_box.LENGTH / 2 - light_box.BOARD, "it leaves the box"


def check_layout() -> None:
    layout = json.loads((OUT_DIR / "layout.json").read_text())
    assert layout["arm_servo"] == arm.servo(arm.open_arm()), "arm_servo is stale"
    reach = json.loads((OUT_DIR / "reach.json").read_text())
    assert reach["tip_in_gripper_m"] == layout["fixed_jaw_tip_in_gripper_m"], (
        "reach.json was measured with another tip; rerun "
        "mahjong_lab.scripts.check_reach --write"
    )
    pan_x, pan_y = layout["pan_axis_xy_m"]
    center_x, center_y = layout["pad"]["center_xy_m"]
    assert abs(center_x - pan_x - pad.CENTER_FROM_PAN_AXIS) < TOLERANCE
    assert abs(center_y - pan_y) < TOLERANCE
    size_x, size_y = layout["pad"]["size_xy_m"]
    inner_x = (-light_box.DEPTH / 2, light_box.DEPTH / 2 - light_box.BOARD)
    inner_y = light_box.LENGTH / 2 - light_box.BOARD
    assert inner_x[0] <= center_x - size_x / 2 and center_x + size_x / 2 <= inner_x[1]
    assert abs(center_y) + size_y / 2 <= inner_y
    (base_x0, base_y0, _), (base_x1, base_y1, _) = layout["cameras"]["front_cam"][
        "stand"
    ]["boxes_m"]["base"]
    assert inner_x[0] <= base_x0 and base_x1 <= inner_x[1], "the stand leaves the box"
    assert -inner_y <= base_y0 and base_y1 <= inner_y, "the stand leaves the box"
    assert base_x0 > center_x + size_x / 2, "the stand's base lies on the pad"
    near, far = layout["tray_zone"]["x_range_m"]
    assert near < far, f"no room for a tray: {near} to {far}"
    tray_x, tray_y, _ = layout["tray"]["pos"]
    tray_dx, tray_dy, _ = layout["tray"]["size_m"]
    assert near <= tray_x - tray_dx / 2 and tray_x + tray_dx / 2 <= far, (
        "the tray leaves the tray zone"
    )
    y0, y1 = layout["tray_zone"]["y_range_m"]
    assert y0 <= tray_y - tray_dy / 2 and tray_y + tray_dy / 2 <= y1
    check_rack_layout(layout)
    slots = layout["parking_slots_m"]
    assert (
        len(slots)
        == sum(f["count"] for f in tiles.manifest_tiles())
        == parking.SLOTS_PER_SIDE**2
    )
    thickness = layout["tile_size_m"][2]
    for x, y, z in slots:
        assert abs(x) < light_box.DEPTH / 2 and abs(y) < light_box.LENGTH / 2
        assert (
            abs(z - light_box.ROOF_TOP - thickness / 2 - parking.CLEARANCE) < TOLERANCE
        )


def main() -> None:
    for name in ("env.usda", "so101.usda"):
        check_resolves(OUT_DIR / name)
    check_env()
    check_arm()
    check_tiles()
    check_tray()
    check_rack()
    check_layout()
    print("scene ok")


if __name__ == "__main__":
    main()
