# /// script
# requires-python = ">=3.13"
# dependencies = ["usd-core==25.11"]
# ///
"""Build the light box, the foam pad and the SO-101 scene that uses them as USD.

Modeled on NVIDIA's Sim-to-Real-SO-101-Workshop scene: an open-front light box
with a ceiling light, a black mat in front of the arm, and static colliders on
everything but the box top and the manipulated objects.

- lightbox.usda: five rigid white PP boards and an Ulanzi UA20 air tube (L110) along
  the middle of the top. The tube is a cylinder whose upper half is the black
  housing and lower half the white diffuser; a RectLight on the diffuser's
  underside does the lighting, since a RectLight emits from one side only.
- foam_pad.usda: an A4, 2 mm black foam sheet.
- scene.usda: room ceiling light as a dome, the box raised 60 cm on a stand
  cube, an SO-101 whose base plate is flush with the middle of the open long
  edge and whose printed parts are Bambu PLA Basic Gold, the pad in front of
  the arm, one mahjong tile on the pad, and a placement tray between the arm
  and the pad whose "tray" variant set picks the pocket from
  scripts/build_trays.py.
- preview.usda: scene.usda plus a second tile seated in the tray, which the
  previews show; training uses scene.usda.

Frame: lightbox.usda and foam_pad.usda put their origin at the center of their
underside. scene.usda puts it on the floor under the center of the stand. In
all three, +z is up, +x runs from the open front toward the back wall, and the
long side is along y.

Usage:
    uv run scripts/fetch_so_arm.py newton_robotstudio_so101   # once
    uv run scripts/build_lightbox.py
"""

import itertools
import math
import os
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "assets/lightbox"
SO101 = ROOT / "assets/so_arm/newton_robotstudio_so101/usd_structured/so101.usda"
MAHJONG = ROOT / "assets/mahjong/red_zhong.usdc"

# Outer dimensions in meters.
LENGTH = 0.90
DEPTH = 0.55
HEIGHT = 0.61
BOARD = 0.005

# Rigid white polypropylene board. The color and satin roughness are estimates;
# 1.49 is the usual refractive index quoted for PP.
PP_SRGB = (0.94, 0.94, 0.93)
PP_ROUGHNESS = 0.4
PP_IOR = 1.49
STAND_SRGB = (0.45, 0.45, 0.45)
HOUSING_SRGB = (0.10, 0.10, 0.10)
FOAM_SRGB = (0.08, 0.08, 0.08)

# Ulanzi UA20 (L110): 3 ft, 20 W, 2820 lux at 0.5 m and 6500 K, 2700-6500 K,
# as given by the user. The diameter is estimated from Ulanzi's product photo,
# and the 1-100% dimming range comes from a UA12 reseller listing.
TUBE = {
    "model": "Ulanzi UA20 Portable Air Tube Light (L110)",
    "length_m": 0.90,
    "diameter_m": 0.09,
    "power_w": 20.0,
    "cri": 95,
    "cct_range_k": Gf.Vec2d(2700, 6500),
    "dimming_range": Gf.Vec2d(0.01, 1.0),
    "illuminance_lux_at_0_5m_6500k": 2820.0,
}
# 6500 K is the tube's coolest setting and the closest to the D65 white point
# of sRGB renders, so object colors read true at the default.
TUBE_CCT = 6500.0
TUBE_SEGMENTS = 32

# A4 landscape: the long side runs along y, facing the arm.
PAD_SIZE = (0.210, 0.297, 0.002)
GOLD_SRGB_HEX = "#E4BD68"  # Bambu Lab PLA Basic Gold (10401)
# Ceiling lights of the room around the box, as a uniform dome. The user has no
# measurement yet, so these are typical indoor values; the ranges are assumed
# bounds for domain randomization.
ROOM = {
    "source": "room ceiling lights",
    "illuminance_lux": 500.0,
    "cct_k": 4000.0,
    "illuminance_lux_range": Gf.Vec2d(300, 1000),
    "cct_range_k": Gf.Vec2d(2700, 6500),
}
# The box stands on a cube of its own footprint, lifting the base to 60 cm.
STAND_HEIGHT = 0.60
TABLE_TOP = STAND_HEIGHT + BOARD
TILE_HALF_THICKNESS = 0.0085
# Placement trays from scripts/build_trays.py, one per variant of /Scene/Tray.
# The tray sits square to the box between the arm and the pad, centered on the
# arm, and the pad sits just beyond it. With the gripper pointing down at table
# height the SO-101 reaches from about 0.07 m out to 0.30 to 0.34 m from its
# base, so the tray's pocket and the tile at the pad's center are both in reach.
TRAY_VARIANTS = ("rect_5x3mm", "round_5mm")
ARM_TO_TRAY = 0.12  # along x, from the arm base origin to the tray center
TRAY_X_JITTER = 0.01
TRAY_Y_RANGE = (-0.08, 0.08)
TRAY_TO_PAD_MIN_GAP = 0.005  # with the tray jittered all the way toward the pad


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def lux_per_nit(width, length, distance, n=400):
    """On-axis illuminance from a one-nit Lambertian rectangle facing the point."""
    total = 0.0
    dx, dy = width / (n // 10), length / n
    for i in range(n // 10):
        x = (i + 0.5) * dx - width / 2
        for j in range(n):
            y = (j + 0.5) * dy - length / 2
            total += distance**2 / (x * x + y * y + distance**2) ** 2
    return total * dx * dy


def new_stage(name, default_prim):
    # Created at its final path so relative references resolve while building.
    stage = Usd.Stage.CreateNew(str(OUT_DIR / name))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{default_prim}")
    stage.SetDefaultPrim(root.GetPrim())
    return stage


def save(stage):
    path = Path(stage.GetRootLayer().realPath)
    # Match the end-of-file-fixer hook: exactly one trailing newline.
    path.write_text(stage.GetRootLayer().ExportToString().rstrip() + "\n")
    print(f"Wrote {path}")


def define_material(stage, path, srgb, roughness, emissive=None, ior=None):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*(srgb_to_linear(c) for c in srgb))
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    if ior is not None:
        shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(ior)
    if emissive is not None:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*emissive)
        )
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def add_collider(prim, approximation=UsdPhysics.Tokens.convexHull):
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)


def add_board(stage, path, lo, hi, material, collide):
    """Axis-aligned box with per-face vertices so each face shades flat."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    faces = [
        [(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)],
        [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for face in faces for p in face])
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr(list(range(24)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr([Gf.Vec3f(*lo), Gf.Vec3f(*hi)])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if collide:
        # Exact for a box, and a primitive box collides in every solver; Newton's
        # MuJoCo solver let a tile fall through a static convex-hull board.
        add_collider(mesh.GetPrim(), UsdPhysics.Tokens.boundingCube)


def add_half_tube(stage, path, radius, length, start_angle, material):
    """Half of a y-axis cylinder spanning 180 degrees from start_angle, capped."""
    y0, y1 = -length / 2, length / 2
    angles = [
        start_angle + math.pi * i / TUBE_SEGMENTS for i in range(TUBE_SEGMENTS + 1)
    ]
    ring = [(radius * math.cos(a), radius * math.sin(a)) for a in angles]
    points, normals, counts = [], [], []
    for (xa, za), (xb, zb) in itertools.pairwise(ring):
        # Wound so the face normal points away from the axis.
        quad = [(xa, y0, za), (xa, y1, za), (xb, y1, zb), (xb, y0, zb)]
        points += quad
        normals += [(p[0] / radius, 0.0, p[2] / radius) for p in quad]
        counts.append(4)
    for y, sign in ((y0, -1.0), (y1, 1.0)):
        for (xa, za), (xb, zb) in itertools.pairwise(ring):
            tri = [(0.0, y, 0.0), (xa, y, za), (xb, y, zb)]
            points += tri if sign < 0 else [tri[0], tri[2], tri[1]]
            normals += [(0.0, sign, 0.0)] * 3
            counts.append(3)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateNormalsAttr([Gf.Vec3f(*n) for n in normals])
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(list(range(len(points))))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(UsdGeom.Mesh.ComputeExtent([Gf.Vec3f(*p) for p in points]))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    # Each half is convex, so the pair collides like the full cylinder.
    add_collider(mesh.GetPrim())


def add_tube_light(stage, center, length):
    radius = TUBE["diameter_m"] / 2
    tube = UsdGeom.Xform.Define(stage, "/LightBox/TubeLight")
    tube.AddTranslateOp().Set(Gf.Vec3d(*center))
    housing = define_material(
        stage, "/LightBox/Looks/TubeHousing", HOUSING_SRGB, roughness=0.6
    )
    diffuser = define_material(
        stage,
        "/LightBox/Looks/TubeDiffuser",
        (1.0, 1.0, 1.0),
        roughness=0.8,
        emissive=(1.0, 1.0, 1.0),
    )
    add_half_tube(stage, "/LightBox/TubeLight/Housing", radius, length, 0.0, housing)
    add_half_tube(
        stage, "/LightBox/TubeLight/Diffuser", radius, length, math.pi, diffuser
    )

    # Luminance of the full 90 cm emitter that gives the rated lux at 0.5 m;
    # a tube this long is no point source at that distance.
    nits = TUBE["illuminance_lux_at_0_5m_6500k"] / lux_per_nit(
        TUBE["diameter_m"], TUBE["length_m"], 0.5
    )
    light = UsdLux.RectLight.Define(stage, "/LightBox/TubeLight/RectLight")
    light.CreateWidthAttr(TUBE["diameter_m"])
    light.CreateHeightAttr(length)
    light.CreateIntensityAttr(round(nits))
    light.CreateExposureAttr(0.0)
    light.CreateNormalizeAttr(False)
    light.CreateEnableColorTemperatureAttr(True)
    light.CreateColorTemperatureAttr(TUBE_CCT)
    # Just below the diffuser, facing down (-z), so the tube does not shadow it.
    light.AddTranslateOp().Set(Gf.Vec3d(0, 0, -radius - 0.001))
    light.GetPrim().SetCustomDataByKey("ulanzi_tube", TUBE)
    return nits


def build_lightbox():
    stage = new_stage("lightbox.usda", "LightBox")
    stage.GetRootLayer().customLayerData = {
        "outer_size_m": Gf.Vec3d(DEPTH, LENGTH, HEIGHT),
        "board_thickness_m": BOARD,
    }
    pp = define_material(
        stage, "/LightBox/Looks/WhitePP", PP_SRGB, PP_ROUGHNESS, ior=PP_IOR
    )
    dx, dy, t = DEPTH / 2, LENGTH / 2, BOARD
    boards = {
        "Base": ((-dx, -dy, 0), (dx, dy, t), True),
        "Back": ((dx - t, -dy, t), (dx, dy, HEIGHT - t), True),
        "Left": ((-dx, dy - t, t), (dx - t, dy, HEIGHT - t), True),
        "Right": ((-dx, -dy, t), (dx - t, -dy + t, HEIGHT - t), True),
        # The workshop top has no collider either; the tube hangs below it.
        "Top": ((-dx, -dy, HEIGHT - t), (dx, dy, HEIGHT), False),
    }
    for name, (lo, hi, collide) in boards.items():
        add_board(stage, f"/LightBox/{name}", lo, hi, pp, collide)
    # The 90 cm tube runs the full length of the top; between the side boards
    # that leaves 89 cm, which the inflatable ends take up by squashing.
    nits = add_tube_light(
        stage,
        (0.0, 0.0, HEIGHT - t - TUBE["diameter_m"] / 2),
        min(TUBE["length_m"], LENGTH - 2 * t),
    )
    save(stage)
    print(f"  tube luminance {nits:.0f} nits")


def build_foam_pad():
    stage = new_stage("foam_pad.usda", "FoamPad")
    stage.GetRootLayer().customLayerData = {"size_m": Gf.Vec3d(*PAD_SIZE)}
    foam = define_material(stage, "/FoamPad/Looks/Foam", FOAM_SRGB, 0.95)
    sx, sy, sz = PAD_SIZE
    # Origin at the center of the underside, so it sits where it is placed.
    add_board(
        stage,
        "/FoamPad/Pad",
        (-sx / 2, -sy / 2, 0.0),
        (sx / 2, sy / 2, sz),
        foam,
        collide=True,
    )
    save(stage)


def open_arm():
    if not SO101.exists():
        raise SystemExit(
            f"{SO101} is missing; run uv run scripts/fetch_so_arm.py newton_robotstudio_so101"
        )
    return Usd.Stage.Open(str(SO101))


def printed_materials(arm):
    """Every SO-101 material except the black STS3215 servos."""
    return [
        prim.GetName()
        for prim in arm.GetPrimAtPath("/so101/Materials").GetChildren()
        if not prim.GetName().startswith("sts3215")
    ]


def arm_footprint(arm):
    """Bounds of the base-link parts that touch the table, in the arm's frame.

    That is the base plate the real arm clamps to a table edge; the driver
    board mount behind it sits 2.6 cm up and may overhang the edge.
    """
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    parts = [
        cache.ComputeWorldBound(prim).ComputeAlignedRange()
        for prim in arm.GetPrimAtPath("/so101/Geometry/base").GetChildren()
        if prim.IsA(UsdGeom.Mesh)
    ]
    bottom = min(part.GetMin()[2] for part in parts)
    footprint = Gf.Range3d()
    for part in parts:
        if part.GetMin()[2] < bottom + 0.001:
            footprint.UnionWith(part)
    return footprint


def add_reference(stage, path, asset, translate, yaw_deg=0.0):
    xform = UsdGeom.Xform.Define(stage, path)
    relative = os.path.relpath(asset, OUT_DIR)
    xform.GetPrim().GetReferences().AddReference(
        relative if relative.startswith("..") else f"./{relative}"
    )
    xform.AddTranslateOp().Set(Gf.Vec3d(*translate))
    if yaw_deg:
        xform.AddRotateZOp().Set(yaw_deg)
    return xform


def build_scene():
    stage = new_stage("scene.usda", "Scene")
    stage.GetRootLayer().customLayerData = {"table_top_z_m": TABLE_TOP}
    UsdPhysics.Scene.Define(stage, "/Scene/PhysicsScene")
    # A uniform dome of L nits puts pi * L lux on an unshaded horizontal surface.
    room = UsdLux.DomeLight.Define(stage, "/Scene/RoomLight")
    room.CreateIntensityAttr(ROOM["illuminance_lux"] / math.pi)
    room.CreateEnableColorTemperatureAttr(True)
    room.CreateColorTemperatureAttr(ROOM["cct_k"])
    room.GetPrim().SetCustomDataByKey("room_light", ROOM)
    stand = define_material(stage, "/Scene/Looks/Stand", STAND_SRGB, 0.8)
    add_board(
        stage,
        "/Scene/Stand",
        (-DEPTH / 2, -LENGTH / 2, 0.0),
        (DEPTH / 2, LENGTH / 2, STAND_HEIGHT),
        stand,
        collide=True,
    )
    add_reference(
        stage, "/Scene/LightBox", OUT_DIR / "lightbox.usda", (0, 0, STAND_HEIGHT)
    )

    # The base plate's rear edge is flush with the open edge, as when the arm is
    # clamped to a table edge, and its underside rests on the box floor.
    arm = open_arm()
    base = arm_footprint(arm)
    arm_pos = (-DEPTH / 2 - base.GetMin()[0], 0.0, TABLE_TOP - base.GetMin()[2])
    add_reference(stage, "/Scene/SO101", SO101, arm_pos)
    gold = Gf.Vec3f(
        *(srgb_to_linear(int(GOLD_SRGB_HEX[i : i + 2], 16) / 255) for i in (1, 3, 5))
    )
    for name in printed_materials(arm):
        prim = stage.OverridePrim(f"/Scene/SO101/Materials/{name}")
        prim.CreateAttribute(
            "inputs:diffuseColor", Sdf.ValueTypeNames.Color3f, custom=False
        ).Set(gold)
    # so101.usda already fixes its base to the /so101 frame, so the arm stays
    # bolted wherever that frame is placed.

    tray_x = arm_pos[0] + ARM_TO_TRAY
    pad_near = tray_x + TRAY_X_JITTER + tray_half_length() + TRAY_TO_PAD_MIN_GAP
    pad_center = (pad_near + PAD_SIZE[0] / 2, 0.0, TABLE_TOP)
    add_reference(stage, "/Scene/FoamPad", OUT_DIR / "foam_pad.usda", pad_center)
    tile_z = pad_center[2] + PAD_SIZE[2] + TILE_HALF_THICKNESS
    # The tile's glyph reads along its +y; turn it so it reads from the arm.
    add_reference(
        stage, "/Scene/Mahjong", MAHJONG, (*pad_center[:2], tile_z), yaw_deg=-90.0
    )
    # Under Newton's MuJoCo solver the tile's rounded convex hull sinks through
    # boxes; a box is within the 1 mm corner radius of the real shape.
    stage.OverridePrim("/Scene/Mahjong/Collision").CreateAttribute(
        "physics:approximation", Sdf.ValueTypeNames.Token, custom=False
    ).Set(UsdPhysics.Tokens.boundingCube)
    add_tray(stage, (tray_x, 0.0))
    save(stage)


def tray_half_length():
    """Largest half extent along x among the tray variants."""
    half = 0.0
    for name in TRAY_VARIANTS:
        tray = Usd.Stage.Open(str(OUT_DIR / f"tray_{name}.usda"))
        extent = UsdGeom.Mesh(tray.GetPrimAtPath("/Tray/Visual")).GetExtentAttr().Get()
        half = max(half, -extent[0][0], extent[1][0])
    return half


def add_tray(stage, center):
    tray = UsdGeom.Xform.Define(stage, "/Scene/Tray")
    variants = tray.GetPrim().GetVariantSets().AddVariantSet("tray")
    for name in TRAY_VARIANTS:
        variants.AddVariant(name)
        variants.SetVariantSelection(name)
        with variants.GetVariantEditContext():
            tray.GetPrim().GetReferences().AddReference(f"./tray_{name}.usda")
    variants.SetVariantSelection(TRAY_VARIANTS[0])
    # Square to the box: the pocket's long axis along x, like the tile on the pad.
    tray.AddTranslateOp().Set(Gf.Vec3d(*center, TABLE_TOP))
    tray.GetPrim().SetCustomDataByKey(
        "tray_randomization",
        {
            "x_range_m": Gf.Vec2d(center[0] - TRAY_X_JITTER, center[0] + TRAY_X_JITTER),
            "y_range_m": Gf.Vec2d(*TRAY_Y_RANGE),
            "yaw": "fixed at 0; the tray stays square to the box",
        },
    )


def build_preview():
    """scene.usda plus a second tile seated in the tray, for looking at only."""
    scene = Usd.Stage.Open(str(OUT_DIR / "scene.usda"))
    tray = scene.GetPrimAtPath("/Scene/Tray")
    seated_z = tray.GetCustomDataByKey("tile_tray")["seated_tile_center_z_m"]
    to_world = UsdGeom.Xformable(tray).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    )
    center = to_world.Transform(Gf.Vec3d(0, 0, seated_z))
    x_axis = to_world.TransformDir(Gf.Vec3d(1, 0, 0))
    tray_yaw = math.degrees(math.atan2(x_axis[1], x_axis[0]))

    stage = new_stage("preview.usda", "Scene")
    stage.GetRootLayer().customLayerData = scene.GetRootLayer().customLayerData
    stage.GetDefaultPrim().GetReferences().AddReference("./scene.usda")
    # The tile's long side (its y) along the pocket's long axis (tray x).
    add_reference(stage, "/Scene/SeatedTile", MAHJONG, center, tray_yaw - 90.0)
    stage.OverridePrim("/Scene/SeatedTile/Collision").CreateAttribute(
        "physics:approximation", Sdf.ValueTypeNames.Token, custom=False
    ).Set(UsdPhysics.Tokens.boundingCube)
    save(stage)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_lightbox()
    build_foam_pad()
    build_scene()
    build_preview()


if __name__ == "__main__":
    main()
