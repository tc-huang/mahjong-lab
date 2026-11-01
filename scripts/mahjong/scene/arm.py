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

"""The SO-101: where it stands in the box, and the v1 wrapper of its USD.

The arm's USD is shared with v0 and the real-arm scripts, so v1 changes it
only through a wrapper layer that references it.
"""

from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from .usd import ROOT, new_stage, reference_path, save

ARM_USD = ROOT / "assets/robots/so_follower/so_follower_12v_vinmooog.usda"
SHOULDER = "/so101/Geometry/base/shoulder"
GRIPPER = f"{SHOULDER}/upper_arm/lower_arm/wrist/gripper"
# Ties among the jaw's lowest points: the precision of the float32 points,
# about 1e-7 m at 0.1 m, rounded up.
FLOAT_TOLERANCE = 1e-6
JAW_MATERIAL = "/so101/Physics/PhysicsMaterial_1"


def open_arm() -> Usd.Stage:
    if not ARM_USD.exists():
        raise SystemExit(
            f"{ARM_USD} is missing; run uv run assets/robots/so_follower/build_so_follower.py"
        )
    return Usd.Stage.Open(str(ARM_USD))


def arm_position(arm: Usd.Stage, box_front_x: float, table_top: float) -> Gf.Vec3d:
    """Where the arm's frame goes: its base plate's rear edge flush with the
    box's open front, as when the real arm is clamped to a table edge, and
    the plate's underside on the box floor."""
    plate = base_plate(arm)
    return Gf.Vec3d(box_front_x - plate.GetMin()[0], 0.0, table_top - plate.GetMin()[2])


def base_plate(arm: Usd.Stage) -> Gf.Range3d:
    """Bounds, in the arm's frame, of the base-link meshes the arm stands on;
    the driver board mount behind them sits higher and may overhang."""
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    parts = [
        cache.ComputeWorldBound(prim).ComputeAlignedRange()
        for prim in arm.GetPrimAtPath("/so101/Geometry/base").GetChildren()
        if prim.IsA(UsdGeom.Mesh)
    ]
    bottom = min(part.GetMin()[2] for part in parts)
    plate = Gf.Range3d()
    for part in parts:
        if part.GetMin()[2] < bottom + 0.001:
            plate.UnionWith(part)
    return plate


def pan_axis_xy(arm: Usd.Stage, position: Gf.Vec3d) -> tuple[float, float]:
    """Where the shoulder_pan axis stands, with the arm's frame at position."""
    shoulder = UsdGeom.Xformable(arm.GetPrimAtPath(SHOULDER))
    axis = shoulder.ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    ).ExtractTranslation()
    return position[0] + axis[0], position[1] + axis[1]


def fixed_jaw_tip(arm: Usd.Stage) -> Gf.Vec3d:
    """The fixed jaw's tip in the gripper body's frame: the lowest point,
    along the gripper's -z, of the gripper body's colliders, which are the
    fixed jaw's. It is a vertex of the convex hull of the jaw's printed part,
    below the capsule and the spheres upstream added at its end. Where
    colliders tie, within FLOAT_TOLERANCE, the middle of them."""
    gripper = arm.GetPrimAtPath(GRIPPER)
    to_gripper = UsdGeom.Xformable(gripper).ComputeLocalToWorldTransform(0).GetInverse()
    lows = []
    for prim in Usd.PrimRange(gripper):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or _body(prim) != gripper:
            continue
        to_jaw = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0) * to_gripper
        scale = to_jaw.GetRow3(0).GetLength()
        for point, radius in _lowest_candidates(prim):
            p = to_jaw.Transform(point)
            lows.append((p[2] - radius * scale, p[0], p[1]))
    low = min(z for z, _, _ in lows)
    tied = [(x, y) for z, x, y in lows if z - low <= FLOAT_TOLERANCE]
    return Gf.Vec3d(
        sum(x for x, _ in tied) / len(tied), sum(y for _, y in tied) / len(tied), low
    )


def _body(prim: Usd.Prim) -> Usd.Prim:
    while not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        prim = prim.GetParent()
    return prim


def _lowest_candidates(prim: Usd.Prim) -> list[tuple[Gf.Vec3d, float]]:
    """Points in the collider's frame, each with a radius, among which its
    lowest point lies in any direction."""
    if prim.IsA(UsdGeom.Cube):
        h = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
        return [
            (Gf.Vec3d(x, y, z), 0.0) for x in (-h, h) for y in (-h, h) for z in (-h, h)
        ]
    if prim.IsA(UsdGeom.Sphere):
        return [(Gf.Vec3d(0, 0, 0), UsdGeom.Sphere(prim).GetRadiusAttr().Get())]
    if prim.IsA(UsdGeom.Capsule):
        capsule = UsdGeom.Capsule(prim)
        axis = Gf.Vec3d(*(float(a == capsule.GetAxisAttr().Get()) for a in "XYZ"))
        half = capsule.GetHeightAttr().Get() / 2
        radius = capsule.GetRadiusAttr().Get()
        return [(axis * half, radius), (axis * -half, radius)]
    if prim.IsA(UsdGeom.Mesh):
        return [(Gf.Vec3d(p), 0.0) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()]
    raise ValueError(f"{prim.GetPath()}: no lowest point for {prim.GetTypeName()}")


def servo(arm: Usd.Stage) -> dict:
    """The servo model the arm's USD carries, as
    assets/robots/so_follower/build_so_follower.py fits it."""
    return dict(arm.GetDefaultPrim().GetCustomDataByKey("servo"))


def wrist_camera(arm: Usd.Stage) -> dict:
    """The wrist webcam's lens and its prim under the arm, from the arm's
    customData."""
    return dict(arm.GetDefaultPrim().GetCustomDataByKey("wrist_camera"))


def write_wrapper(path: Path) -> tuple[list[str], list[str]]:
    """The arm's USD with no friction of its own on the jaws and the wrist
    camera mount: their colliders' binding to JAW_MATERIAL, a provisional
    value from the literature, is blocked, so the simulator's default
    applies. The spheres that are not colliders, upstream's 5 mm markers of
    the base and gripper frames, are deactivated: they are guides RTX does
    not render, but Newton's renderer draws them, in both cameras, where
    the real arm has nothing. Returns the colliders unbound and the markers
    deactivated."""
    stage = new_stage(path, "so101")
    stage.GetDefaultPrim().GetReferences().AddReference(reference_path(ARM_USD, path))
    unbound, markers = [], []
    for prim in stage.Traverse():
        binding = prim.GetRelationship("material:binding:physics")
        if binding and [str(t) for t in binding.GetTargets()] == [JAW_MATERIAL]:
            binding.SetTargets([])
            unbound.append(str(prim.GetPath()))
        if prim.IsA(UsdGeom.Sphere) and not prim.HasAPI(UsdPhysics.CollisionAPI):
            markers.append(prim.GetPath())
    for marker in markers:
        stage.GetPrimAtPath(marker).SetActive(False)
    save(stage)
    return unbound, [str(m) for m in markers]
