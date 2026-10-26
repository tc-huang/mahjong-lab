# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy", "usd-core==25.11"]
# ///
"""Bundle recorded light box episodes as one animated USD, for rendering.

Takes the .npz recordings of src/env/lightbox/newton/record.py, one per episode,
and writes a self-contained directory: the scene they were recorded in and
every file it depends on, at their paths relative to the repository, plus
replay/replay.usdc, which places one copy of the scene per recording side by
side along y and animates each copy's rigid bodies with the recorded poses as
time samples. Physics is switched off, so a renderer that plays the timeline
shows exactly what Newton simulated. The bundle also carries
scripts/replay/render_replay_isaac_sim.py, which renders it. Cameras under /World/Cameras: close_<i>
on each copy's arm, pad and rack, and wide on the whole row.

Usage:
    uv run scripts/replay/build_replay_stage.py --out DIR recording.npz [...]
"""

import argparse
import math
import shutil
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils, Vt

ROOT = Path(__file__).resolve().parents[2]
# Centers of neighbouring copies along y; the box and its stand are 0.9 m long.
SPACING = 1.0
# 16:9 cameras with a 36 mm wide sensor. (position, look-at) in a copy's
# frame for close_<i>, and in the row's for wide; focal length in mm.
APERTURE = (36.0, 20.25)
# From the arm's left, where the glyphs in the rack face the camera past the arm.
CLOSE = ((-0.50, 0.30, 0.92), (-0.06, 0.0, 0.64), 30.0)
WIDE_DISTANCE = 3.4


def pose_matrix(pose):
    """Row-vector matrix of a Newton transform (px, py, pz, qx, qy, qz, qw)."""
    x, y, z, qx, qy, qz, qw = map(float, pose)
    matrix = Gf.Matrix4d(1)
    matrix.SetRotateOnly(Gf.Quatd(qw, qx, qy, qz))
    matrix.SetTranslateOnly(Gf.Vec3d(x, y, z))
    return matrix


def look_at(position, target):
    forward = (Gf.Vec3d(*target) - Gf.Vec3d(*position)).GetNormalized()
    right = Gf.Cross(forward, Gf.Vec3d(0, 0, 1)).GetNormalized()
    up = Gf.Cross(right, forward)
    return Gf.Matrix4d(*right, 0, *up, 0, *(-forward), 0, *position, 1)


def bundle_dependencies(scene, out):
    """Copy the scene and all it depends on to out, keeping repo paths."""
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(scene))
    if unresolved:
        raise SystemExit(f"unresolved dependencies: {unresolved}")
    files = {Path(layer.realPath) for layer in layers} | {Path(a) for a in assets}
    for path in sorted(files):
        target = out / path.resolve().relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    return len(files), sum(p.stat().st_size for p in files)


def body_rig(source, labels):
    """Per recorded body that is a prim of the scene: (its index, its local
    scale matrix, the index of its nearest recorded ancestor or None, and its
    USD parent's rest transform relative to that ancestor, or to the scene if
    there is none).

    Newton's poses leave out scale, which the arm's links carry as an op.
    """
    cache = UsdGeom.XformCache()
    index = {label: i for i, label in enumerate(labels)}
    rig = {}
    for i, label in enumerate(labels):
        prim = source.GetPrimAtPath(label)
        if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        scale = Gf.Vec3d(1, 1, 1)
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                scale = Gf.Vec3d(*op.Get())
        parent = prim.GetParent()
        relative = cache.GetLocalToWorldTransform(parent)
        body = parent
        while body.GetPath() != "/" and str(body.GetPath()) not in index:
            body = body.GetParent()
        ancestor = index.get(str(body.GetPath()))
        if ancestor is not None:
            relative = relative * cache.GetLocalToWorldTransform(body).GetInverse()
        rig[label] = (i, Gf.Matrix4d(1).SetScale(scale), ancestor, relative)
    return rig


def animate(stage, env, rig, poses):
    """Author each body's local transform per frame under env."""
    scales = {i: scale for i, scale, _, _ in rig.values()}
    for label, (i, scale, ancestor, relative) in rig.items():
        prim = stage.OverridePrim(env + label.removeprefix("/Scene"))
        order = prim.CreateAttribute(
            "xformOpOrder",
            Sdf.ValueTypeNames.TokenArray,
            variability=Sdf.VariabilityUniform,
        )
        order.Set(["xformOp:transform"])
        attr = prim.CreateAttribute("xformOp:transform", Sdf.ValueTypeNames.Matrix4d)
        for frame, frame_poses in enumerate(poses):
            world = scale * pose_matrix(frame_poses[i])
            parent = relative
            if ancestor is not None:
                parent = (
                    relative * scales[ancestor] * pose_matrix(frame_poses[ancestor])
                )
            attr.Set(world * parent.GetInverse(), frame)


def check(stage, env, offset, rig, poses):
    """The composed world transforms match the recording, frame by frame."""
    worst = 0.0
    for frame in (0, len(poses) // 2, len(poses) - 1):
        cache = UsdGeom.XformCache(frame)
        for label, (i, scale, _, _) in rig.items():
            prim = stage.GetPrimAtPath(env + label.removeprefix("/Scene"))
            got = cache.GetLocalToWorldTransform(prim)
            want = scale * pose_matrix(poses[frame][i]) * offset
            worst = max(worst, float(np.abs(np.array(got) - np.array(want)).max()))
    assert worst < 1e-5, f"{env}: replayed transforms off by {worst}"
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = [np.load(path) for path in args.recordings]
    scenes = {str(run["scene"]) for run in runs}
    assert len(scenes) == 1, f"recordings come from different scenes: {scenes}"
    scene = ROOT / scenes.pop()
    fps = int(runs[0]["fps"])
    frames = max(len(run["poses"]) for run in runs)

    if args.out.exists():
        shutil.rmtree(args.out)
    count, size = bundle_dependencies(scene, args.out)
    print(f"bundled {count} files, {size / 1e6:.1f} MB")
    # The renderer runs from the bundle; see cloud/skypilot/render_replay.yaml.
    shutil.copy2(ROOT / "scripts/replay/render_replay_isaac_sim.py", args.out)

    source = Usd.Stage.Open(str(scene))
    path = args.out / "replay/replay.usdc"
    path.parent.mkdir(parents=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(frames - 1)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    stage.GetRootLayer().customLayerData = {
        "recordings": Vt.StringArray([p.name for p in args.recordings]),
        "succeeded": Vt.BoolArray([bool(run["ok"]) for run in runs]),
    }
    relative = Path("..") / scene.relative_to(ROOT)

    cameras = UsdGeom.Scope.Define(stage, "/World/Cameras").GetPath()
    for n, run in enumerate(runs):
        y = (n - (len(runs) - 1) / 2) * SPACING
        env = f"/World/env_{n}"
        xform = UsdGeom.Xform.Define(stage, env)
        xform.GetPrim().GetReferences().AddReference(str(relative))
        xform.AddTranslateOp().Set(Gf.Vec3d(0, y, 0))
        # Rendering only: the bodies follow their time samples.
        stage.OverridePrim(f"{env}/PhysicsScene").SetActive(False)
        if n:
            # One room dome is enough; each copy brings its own.
            stage.OverridePrim(f"{env}/RoomLight").SetActive(False)
        rig = body_rig(source, [str(label) for label in run["labels"]])
        animate(stage, env, rig, run["poses"])
        worst = check(
            stage, env, Gf.Matrix4d(1).SetTranslate((0, y, 0)), rig, run["poses"]
        )
        position, target, focal = CLOSE
        add_camera(
            stage,
            cameras.AppendChild(f"close_{n}"),
            look_at(Gf.Vec3d(*position) + (0, y, 0), Gf.Vec3d(*target) + (0, y, 0)),
            focal,
        )
        print(
            f"{env}: {args.recordings[n].name}, ok={bool(run['ok'])}, "
            f"{len(rig)} bodies, {len(run['poses'])} frames, worst error {worst:.1e}"
        )
    half = (len(runs) - 1) / 2 * SPACING + 0.5
    # Front left of the row, high enough to see into every box.
    wide = Gf.Vec3d(-WIDE_DISTANCE, -0.6 * half, 1.55)
    focal = APERTURE[0] / 2 / math.tan(math.atan2(half * 1.25, WIDE_DISTANCE))
    add_camera(
        stage,
        cameras.AppendChild("wide"),
        look_at(wide, Gf.Vec3d(0, 0, 0.8)),
        focal,
    )
    floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
    side = 20.0
    floor.CreatePointsAttr(
        [(-side, -side, 0), (side, -side, 0), (side, side, 0), (-side, side, 0)]
    )
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateExtentAttr([(-side, -side, 0), (side, side, 0)])
    material = UsdShade.Material.Define(stage, "/World/Looks/Floor")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/Floor/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    # A light grey, matte concrete-like floor; there is none in the scene.
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        (0.35, 0.35, 0.34)
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    print(f"Wrote {path}: {frames} frames at {fps} fps")


def add_camera(stage, path, pose, focal):
    camera = UsdGeom.Camera.Define(stage, path)
    camera.CreateFocalLengthAttr(focal)
    camera.CreateHorizontalApertureAttr(APERTURE[0])
    camera.CreateVerticalApertureAttr(APERTURE[1])
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
    camera.AddTransformOp().Set(pose)


if __name__ == "__main__":
    main()
