# /// script
# requires-python = ">=3.13"
# dependencies = ["usd-core==26.8"]
# ///
"""Package a replay from build_replay_stage.py as USDZ for AR Quick Look.

AR Quick Look on an iPhone or iPad plays the replay's time samples at 1:1 on a
real surface, so a scripted episode can be watched as a ghost arm inside the
real light box before the real arm runs it. Only the first copy of the scene,
env_0, is kept.

The replay is Z up in meters; the package is Y up in centimeters, the units
USDZ assumes when they are not read, and moved down by --floor_z so that the
light box's floor, not the stand under it, lands on the detected plane. The
stand, the floor, the lights and the cameras are left out. --ghost keeps only
the arm, the tiles and the rack, at --opacity.

Usage:
    uv run scripts/replay/replay_to_usdz.py DIR/replay/replay.usdc --out OUT.usdz [--ghost]

Check the package with macOS's usdchecker --arkit OUT.usdz; usd-core's
compliance checker cannot find the shader definitions it needs.
"""

import argparse
import tempfile
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdUtils

ENV = "/World/env_0"
DROP = (
    "/World/Floor",
    "/World/Cameras",
    f"{ENV}/Stand",
    f"{ENV}/RoomLight",
    f"{ENV}/side_cam",
    f"{ENV}/LightBox/TubeLight",
)
GHOST_KEEP = ("SO101", "Mahjong", "Rack", "Looks")
# The light box's floor in the scenes of assets/scenes/lightbox, in m.
FLOOR_Z = 0.60


def trim(stage: Usd.Stage, ghost: bool, opacity: float) -> None:
    for path in DROP:
        prim = stage.GetPrimAtPath(path)
        if prim:
            prim.SetActive(False)
    if not ghost:
        return
    for prim in stage.GetPrimAtPath(ENV).GetChildren():
        if prim.GetName() not in GHOST_KEEP:
            prim.SetActive(False)
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(prim)
        if shader.GetIdAttr().Get() == "UsdPreviewSurface":
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)


def wrap(flat: Path, path: Path, source: Usd.Stage, floor_z: float) -> None:
    """A Y-up centimeter stage at path that references flat's /World."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    stage.SetStartTimeCode(source.GetStartTimeCode())
    stage.SetEndTimeCode(source.GetEndTimeCode())
    stage.SetTimeCodesPerSecond(source.GetTimeCodesPerSecond())
    stage.SetFramesPerSecond(source.GetTimeCodesPerSecond())
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())
    root.AddRotateXOp().Set(-90.0)
    root.AddScaleOp().Set(Gf.Vec3f(100, 100, 100))
    root.AddTranslateOp().Set(Gf.Vec3d(0, 0, -floor_z))
    world = UsdGeom.Xform.Define(stage, "/Root/World")
    world.GetPrim().GetReferences().AddReference(str(flat), "/World")
    stage.GetRootLayer().Save()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("replay", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ghost", action="store_true")
    parser.add_argument("--opacity", type=float, default=0.55)
    parser.add_argument("--floor_z", type=float, default=FLOOR_Z)
    args = parser.parse_args()

    stage = Usd.Stage.Open(str(args.replay))
    trim(stage, args.ghost, args.opacity)
    with tempfile.TemporaryDirectory() as tmp:
        flat = Path(tmp) / "flat.usdc"
        stage.Export(str(flat))
        wrapper = Path(tmp) / "scene.usdc"
        wrap(flat, wrapper, stage, args.floor_z)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if not UsdUtils.CreateNewARKitUsdzPackage(
            Sdf.AssetPath(str(wrapper)), str(args.out)
        ):
            raise SystemExit(f"could not package {args.out}")
    print(f"wrote {args.out}, {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
