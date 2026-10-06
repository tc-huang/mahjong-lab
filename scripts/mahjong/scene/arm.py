"""The SO-101: where it stands in the box, and the v1 wrapper of its USD.

The arm's USD is shared with v0 and the real-arm scripts, so v1 changes it
only through a wrapper layer that references it.
"""

from pathlib import Path

from pxr import Gf, Usd, UsdGeom

from .usd import ROOT, new_stage, reference_path, save

ARM_USD = ROOT / "assets/robots/so_follower/so_follower_12v_vinmooog.usda"
SHOULDER = "/so101/Geometry/base/shoulder"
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


def servo(arm: Usd.Stage) -> dict:
    """The servo model the arm's USD carries, as
    assets/robots/so_follower/build_so_follower.py fits it."""
    return dict(arm.GetDefaultPrim().GetCustomDataByKey("servo"))


def wrist_camera(arm: Usd.Stage) -> dict:
    """The wrist webcam's lens and its prim under the arm, from the arm's
    customData."""
    return dict(arm.GetDefaultPrim().GetCustomDataByKey("wrist_camera"))


def write_wrapper(path: Path) -> list[str]:
    """The arm's USD with no friction of its own on the jaws and the wrist
    camera mount: their colliders' binding to JAW_MATERIAL, a provisional
    value from the literature, is blocked, so the simulator's default
    applies. Returns the colliders unbound."""
    stage = new_stage(path, "so101")
    stage.GetDefaultPrim().GetReferences().AddReference(reference_path(ARM_USD, path))
    unbound = []
    for prim in stage.Traverse():
        binding = prim.GetRelationship("material:binding:physics")
        if binding and [str(t) for t in binding.GetTargets()] == [JAW_MATERIAL]:
            binding.SetTargets([])
            unbound.append(str(prim.GetPath()))
    save(stage)
    return unbound
