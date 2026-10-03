# /// script
# requires-python = ">=3.13,<3.14"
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
  cube, an SO-101 with a Vinmooog wrist webcam
  (assets/robots/so_follower/build_so_follower.py) whose base plate is flush
  with the middle of the open long edge and whose printed parts are Bambu PLA
  Basic Gold, the pad in front of the arm, one mahjong tile on the pad, and a
  placement tray between the arm and the pad whose "tray" variant set picks
  the pocket from scripts/build_trays.py.
- scene_stand.usda: scene.usda without the tray, for standing the tile up on
  the pad's center line; its layer's customLayerData["tile_stand"] holds the target
  and the success tolerances.
- scene_hand.usda: scene_stand.usda plus a green dragon, for standing both
  tiles up side by side like a hand; customLayerData["tile_hand"] holds the
  target and the tolerances.
- scene_rack_one.usda: scene_stand.usda plus the rack from
  scripts/lightbox/build_rack.py just off the pad's near edge, for setting the one tile
  up in it against the stop; customLayerData["tile_rack_one"].
- scene_rack.usda: scene_hand.usda plus the rack, for setting both tiles up
  in it as a hand; customLayerData["tile_rack"] holds the order and the
  tolerances.
- scene_pick.usda: the rack and five tiles on the pad, 1, 2 and 3 of
  characters, 2 of dots and 2 of bamboo, for setting the 2 of characters
  alone in the rack; customLayerData["tile_pick"] lists the tiles on the pad
  and the one to pick.
- scene_sequence.usda: scene_pick.usda's layout, for setting the 1, 2 and 3
  of characters in the rack in that order; customLayerData["tile_sequence"].
- scene_reach.usda: no rack, and seven tiles on the pad, scene_pick.usda's five
  and both dragons, for hovering the closed jaws over one of them;
  customLayerData["tile_reach_fixed"] always names the 2 of dots, and
  ["tile_reach_random"] any of the seven.
- scene_reach_single.usda: scene_reach.usda with the 2 of dots alone;
  customLayerData["tile_reach_single"].
- Cameras: gripper_cam at the wrist webcam's lens, and side_cam above the
  work area after NVIDIA's workshop, with no mount.
- preview.usda: scene.usda plus a second tile seated in the tray, which the
  previews show; training uses scene.usda.
- preview_rack.usda: scene_rack.usda with both tiles resting in the rack as
  a finished hand, for the rack's preview.
- lab/: wrappers for Isaac Lab (src/env/lightbox/isaaclab), which spawns the static
  scene, the arm and the tiles separately; see build_lab().

Frame: lightbox.usda and foam_pad.usda put their origin at the center of their
underside. scene.usda puts it on the floor under the center of the stand. In
all three, +z is up, +x runs from the open front toward the back wall, and the
long side is along y.

Usage:
    uv run assets/robots/so_follower/fetch_so_arm.py newton_robotstudio_so101 therobotstudio_wrist_cam_vinmooog   # once
    uv run assets/robots/so_follower/build_so_follower.py
    uv run scripts/lightbox/build_rack.py
    uv run scripts/lightbox/build_lightbox.py
"""

import itertools
import json
import math
import os
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "assets/scenes/lightbox"
SO101 = ROOT / "assets/robots/so_follower/so_follower_12v_vinmooog.usda"
MAHJONG = ROOT / "assets/objects/mahjong/red_zhong.usdc"
MAHJONG_FA = ROOT / "assets/objects/mahjong/tiles/dragon_green.usda"
OBJECTS = ROOT / "assets/objects"
RACK = OBJECTS / "rack/rack.usda"  # scripts/lightbox/build_rack.py
TRAY_DIR = OBJECTS / "tray"  # scripts/lightbox/build_trays.py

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
TILE_HALF_LENGTH = 0.0145
# scene_stand.usda's task: stand the tile on its short end, glyph upright and
# facing the arm, on the pad's center line STAND_REACH from the shoulder_pan
# axis, 2.2 cm short of the pad's center. Laid flat there before it is tipped
# up, the tile reaches 3 cm further out, which is as far as the arm reaches
# top-down with room to carry it in above other tiles.
STAND_REACH = 0.21
TILE_STAND = {
    # Long, short and thick, as in the trays' tile_tray customData.
    "tile_size_m": Gf.Vec3d(2 * TILE_HALF_LENGTH, 0.022, 2 * TILE_HALF_THICKNESS),
    "max_tilt_deg": 10.0,
    "max_face_yaw_error_deg": 20.0,
    "max_position_error_m": 0.02,
    "height_tolerance_m": 0.002,
}
# scene_hand.usda's task: stand both tiles up side by side in a row centered on
# the stand target, like a hand, glyphs facing the arm. `order` lists them left to right
# as seen from the arm. The row counts as closed when the tiles' sides are at
# most max_gap_m apart, and as straight when their centers are at most
# max_depth_offset_m apart toward the arm and their faces turn by at most
# max_relative_yaw_deg.
TILE_HAND = {
    **TILE_STAND,
    "order": Vt.StringArray(["/Scene/Mahjong", "/Scene/Mahjong2"]),
    "max_gap_m": 0.003,
    "max_depth_offset_m": 0.004,
    "max_relative_yaw_deg": 10.0,
}
# scene_rack.usda's task: both tiles in the rack, standing on the groove floor
# and leaning back on it, glyphs facing the arm, in `order` from the arm's
# left: the first against the rack's end stop, the next against it. A tile
# counts as in place when it leans within max_lean_error_deg of the floor's
# slope, its face turns at most max_face_yaw_error_deg from square to the
# rack, and its center is within height_tolerance_m of resting on the floor;
# the row, when the stop and each tile are at most max_gap_m from the next.
# The policy stands each tile up on the pad first, at tile_stand's target.
TILE_RACK = {
    **TILE_STAND,
    "order": Vt.StringArray(["/Scene/Mahjong", "/Scene/Mahjong2"]),
    "rack": "/Scene/Rack",
    "max_lean_error_deg": 4.0,
    "max_face_yaw_error_deg": 10.0,
    "height_tolerance_m": 0.0015,
    "max_gap_m": 0.002,
}
# scene_rack_one.usda's task: the rack task with the red dragon alone.
TILE_RACK_ONE = {**TILE_RACK, "order": Vt.StringArray(["/Scene/Mahjong"])}
# scene_pick.usda and scene_sequence.usda: the rack task with more tiles on the
# pad than go into the rack. `tiles` lists every tile on the pad, `order` the
# ones to set in the rack from the arm's left; the rest stay out of it. The
# decoys share the targets' suit or rank, so picking the right one takes
# reading both.
SELECT_TILES = ("characters_1", "characters_2", "characters_3", "dots_2", "bamboo_2")
TILES_DIR = ROOT / "assets/objects/mahjong/tiles"
TILE_PATHS = {name: f"/Scene/Tiles/{name}" for name in SELECT_TILES}
TILE_PICK = {
    **TILE_RACK,
    "tiles": Vt.StringArray(list(TILE_PATHS.values())),
    "order": Vt.StringArray([TILE_PATHS["characters_2"]]),
}
TILE_SEQUENCE = {
    **TILE_PICK,
    "order": Vt.StringArray(
        [TILE_PATHS[name] for name in ("characters_1", "characters_2", "characters_3")]
    ),
}
# scene_reach.usda and scene_reach_single.usda: hover the closed jaws over one
# tile and stay there; nothing is grasped. Every episode lays out all of
# `layout`, in that order, the same way, and keeps `tiles` on the pad, so a
# seed puts the target at the same place in every variant. The target is drawn
# from `targets`. The pointer, a point in the gripper body's frame (pick_place's
# GRASP_POINT, between the jaw pads), counts as over a tile when it is within
# success_radius_m of its center across and hover_band_m above it; no tile may
# move more than max_tile_shift_m. A policy has settled there once no arm joint
# turns faster than max_joint_speed_rad_s.
#
# - single: the 2 of dots alone, for reaching precision.
# - fixed: all seven, always the 2 of dots: the decoys share its rank or are
#   other suits, which 224 x 224 policy inputs still tell apart.
# - random: all seven, any of them, named in the instruction; the 1, 2 and 3 of
#   characters differ only by strokes that 224 x 224 blurs at the pad's far end.
REACH_TILES = (*SELECT_TILES, "dragon_red", "dragon_green")
REACH_PATHS = {name: f"/Scene/Tiles/{name}" for name in REACH_TILES}
REACH_ASSETS = {
    **{name: TILES_DIR / f"{name}.usda" for name in SELECT_TILES},
    "dragon_red": MAHJONG,
    "dragon_green": MAHJONG_FA,
}
REACH_TARGET = REACH_PATHS["dots_2"]
TILE_REACH_RANDOM = {
    "layout": Vt.StringArray(list(REACH_PATHS.values())),
    "tiles": Vt.StringArray(list(REACH_PATHS.values())),
    "targets": Vt.StringArray(list(REACH_PATHS.values())),
    "pointer_in_gripper_m": Gf.Vec3d(0.007, 0.0, -0.098),
    "success_radius_m": 0.012,
    "hover_band_m": Gf.Vec2d(0.02, 0.05),
    "max_tile_shift_m": 0.005,
    "max_joint_speed_rad_s": 0.1,
    "min_tile_spacing_m": 0.045,
}
TILE_REACH_FIXED = {**TILE_REACH_RANDOM, "targets": Vt.StringArray([REACH_TARGET])}
TILE_REACH_SINGLE = {**TILE_REACH_FIXED, "tiles": Vt.StringArray([REACH_TARGET])}
# The tasks Isaac Lab gets (src/env/lightbox/isaaclab): the scene, the key of
# its task customLayerData, and the tray variant. The tray tasks have no task
# customLayerData; theirs is the tray's tile_tray customData.
LAB_TASKS = {
    "tray_round": ("scene.usda", None, "round_5mm"),
    "tray_rect": ("scene.usda", None, "rect_5x3mm"),
    "stand": ("scene_stand.usda", "tile_stand", None),
    "rack_one": ("scene_rack_one.usda", "tile_rack_one", None),
    "rack": ("scene_rack.usda", "tile_rack", None),
    "pick": ("scene_pick.usda", "tile_pick", None),
    "sequence": ("scene_sequence.usda", "tile_sequence", None),
    "reach_single": ("scene_reach_single.usda", "tile_reach_single", None),
    "reach_fixed": ("scene_reach.usda", "tile_reach_fixed", None),
    "reach_random": ("scene_reach.usda", "tile_reach_random", None),
}
# Isaac Lab's static scenes (lab/env_<name>.usda): the scene each is cut from,
# and the prims taken out of it, which Isaac Lab spawns itself or which the
# tasks do not have. "open" has neither tray nor rack.
LAB_ENVS = {
    "open": ("scene_stand.usda", ("PhysicsScene", "SO101", "Mahjong")),
    "rack": ("scene_sequence.usda", ("PhysicsScene", "SO101", "Tiles")),
}
# Depth of the collider that backs the pad in the Isaac Lab scene (build_lab).
PAD_COLLIDER_DEPTH = 0.05
# The rack sits square to the box between the arm and the pad, centered on the
# arm, its back this far short of the pad's near edge.
RACK_TO_PAD_GAP = 0.005
# Placement trays from scripts/lightbox/build_trays.py, one per variant of /Scene/Tray.
# The tray sits square to the box between the arm and the pad, centered on the
# arm, and the pad sits just beyond it. With the gripper pointing down at table
# height the SO-101 reaches from about 0.07 m out to 0.30 to 0.34 m from its
# base, so the tray's pocket and the tile at the pad's center are both in reach.
TRAY_VARIANTS = ("rect_5x3mm", "round_5mm")
ARM_TO_TRAY = 0.12  # along x, from the arm base origin to the tray center
TRAY_X_JITTER = 0.01
TRAY_Y_RANGE = (-0.08, 0.08)
TRAY_TO_PAD_MIN_GAP = 0.005  # with the tray jittered all the way toward the pad
# Both cameras render at 640 x 480, as the two of NVIDIA's
# Sim-to-Real-SO-101-Workshop (task_env_cfg.py at commit ce807d9) do. Only the
# ratio of focal length to aperture sets the field of view, and the vertical
# aperture follows from the resolution. gripper_cam is the arm's wrist webcam;
# its pose and lens are in the arm's customData["wrist_camera"].
CAMERA_RESOLUTION = (640, 480)
CAMERA_CLIPPING_RANGE = (0.01, 10.0)
# side_cam is a Logitech C920 on an upright stand on the box floor, beside
# the pad's left edge, its lens 30 cm above the floor (the owner's limit is
# 35), facing the right wall square and looking down 54 degrees at the pad;
# customData["camera"]["placement_in_box"] gives it in box measurements. It is
# as close as it gets while the pad, the tray and the rack all stay in frame:
# a tile on the pad
# spans about 46 px, half as much again as from the first pose, 0.39 m out,
# so the suits and most ranks can be told apart. Its position and aim are
# offsets from where the shoulder_pan axis meets the table. The stand is
# 0.33 m from that axis and the camera and the stand have colliders; the
# scripted policies were run to check that the arm does not touch them.
# Logitech gives f = 3.67 mm. The vertical field of view is the real C920's at
# 640 x 480, calibrated with scripts/real/calibrate_camera.py (fy 619.4 px);
# its distortion and off-centre principal point are not modelled.
C920_FOCAL_LENGTH = 3.67
C920_VERTICAL_FOV_DEG = 42.36
SIDE_CAMERA = {
    "source": "Logitech C920 on an upright stand left of the arm",
    "position_from_pan_axis_m": Gf.Vec3d(0.22, 0.24, 0.30),
    "look_at_from_pan_axis_m": Gf.Vec3d(0.22, 0.02, 0.0),
    "focal_length": C920_FOCAL_LENGTH,
    "horizontal_aperture": 2
    * C920_FOCAL_LENGTH
    * math.tan(math.radians(C920_VERTICAL_FOV_DEG) / 2)
    * CAMERA_RESOLUTION[0]
    / CAMERA_RESOLUTION[1],
    # NVIDIA's workshop's reset randomization of its external camera's pose.
    "position_jitter_m": Gf.Vec3d(0.02, 0.02, 0.01),
    "rotation_jitter_rad": Gf.Vec3d(0.05, 0.05, 0.05),
}
C920 = OBJECTS / "c920/c920.usda"  # scripts/lightbox/build_c920.py
STAND_SRGB_C920 = (0.30, 0.30, 0.30)
STAND_POST = 0.015  # square section of the upright
STAND_BASE = (0.07, 0.006)  # square base plate on the floor: side, thickness
STAND_BLOCK = 0.02  # cube under the camera, where the tripod screw goes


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
            f"{SO101} is missing; run uv run assets/robots/so_follower/build_so_follower.py"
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


def reference_path(asset):
    """asset as a reference from a layer in OUT_DIR: a path relative to it."""
    relative = os.path.relpath(asset, OUT_DIR)
    return relative if relative.startswith("..") else f"./{relative}"


def add_reference(stage, path, asset, translate, yaw_deg=0.0):
    xform = UsdGeom.Xform.Define(stage, path)
    xform.GetPrim().GetReferences().AddReference(reference_path(asset))
    xform.AddTranslateOp().Set(Gf.Vec3d(*translate))
    if yaw_deg:
        xform.AddRotateZOp().Set(yaw_deg)
    return xform


def build_scene(filename="scene.usda", task="tray"):
    """The box, the arm, the pad, the tiles and the cameras, for one task.

    "tray" adds the placement tray, "stand" leaves it out, and "hand" also adds
    a second tile, the green dragon; "rack_one" adds the rack to "stand", and
    "rack" to "hand". "pick" and "sequence" have the rack and SELECT_TILES on
    the pad instead of the dragons; "reach" has REACH_TILES and no rack, and
    "reach_single" its target alone. The pad stays where the tray layout puts it in all of them, so
    the scenes share one layout.
    """
    stage = new_stage(filename, "Scene")
    stage.GetRootLayer().customLayerData = {"table_top_z_m": TABLE_TOP}
    physics = UsdPhysics.Scene.Define(stage, "/Scene/PhysicsScene").GetPrim()
    # so101.usda's own PhysicsScene is not referenced, so carry over its
    # contact settings; with MuJoCo's default pyramidal cone and impratio 1 a
    # held tile slowly slides out of the gripper.
    physics.AddAppliedSchema("MjcSceneAPI")
    physics.CreateAttribute(
        "mjc:option:cone",
        Sdf.ValueTypeNames.Token,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set("elliptic")
    physics.CreateAttribute(
        "mjc:option:impratio",
        Sdf.ValueTypeNames.Double,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set(10.0)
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
    if task in ("pick", "sequence"):
        UsdGeom.Xform.Define(stage, "/Scene/Tiles")
        tiles = [(TILE_PATHS[n], TILES_DIR / f"{n}.usda") for n in SELECT_TILES]
        spacing = 0.05
    elif task in ("reach", "reach_single"):
        UsdGeom.Xform.Define(stage, "/Scene/Tiles")
        tiles = [
            (REACH_PATHS[n], REACH_ASSETS[n])
            for n in REACH_TILES
            if task == "reach" or REACH_PATHS[n] == REACH_TARGET
        ]
        spacing = 0.04
    else:
        tiles = [("/Scene/Mahjong", MAHJONG)]
        if task in ("hand", "rack"):
            tiles.append(("/Scene/Mahjong2", MAHJONG_FA))
        spacing = 0.08
    for i, (path, asset) in enumerate(tiles):
        # Side by side across the pad, from the arm's left; episodes place
        # them anew anyway.
        y = ((len(tiles) - 1) / 2 - i) * spacing
        add_tile(stage, path, asset, (pad_center[0], y, tile_z))
    standing_z = pad_center[2] + PAD_SIZE[2] + TILE_HALF_LENGTH
    if task == "tray":
        add_tray(stage, (tray_x, 0.0))
    elif task == "reach":
        stage.GetRootLayer().customLayerData = {
            "table_top_z_m": TABLE_TOP,
            "tile_reach_fixed": TILE_REACH_FIXED,
            "tile_reach_random": TILE_REACH_RANDOM,
        }
    elif task == "reach_single":
        stage.GetRootLayer().customLayerData = {
            "table_top_z_m": TABLE_TOP,
            "tile_reach_single": TILE_REACH_SINGLE,
        }
    else:
        key, spec = {
            "stand": ("tile_stand", TILE_STAND),
            "hand": ("tile_hand", TILE_HAND),
            "rack_one": ("tile_rack_one", TILE_RACK_ONE),
            "rack": ("tile_rack", TILE_RACK),
            "pick": ("tile_pick", TILE_PICK),
            "sequence": ("tile_sequence", TILE_SEQUENCE),
        }[task]
        if task in ("rack_one", "rack", "pick", "sequence"):
            add_rack(stage, pad_near)
        stage.GetRootLayer().customLayerData = {
            "table_top_z_m": TABLE_TOP,
            key: {
                **spec,
                "target_xy_m": Gf.Vec2d(
                    pan_axis_xy(arm, arm_pos)[0] + STAND_REACH, pad_center[1]
                ),
                "standing_tile_center_z_m": standing_z,
            },
        }
    add_cameras(stage, arm, arm_pos, TABLE_TOP)
    save(stage)


def add_tile(stage, path, asset, position):
    # The tile's glyph reads along its +y; turn it so it reads from the arm.
    add_reference(stage, path, asset, position, yaw_deg=-90.0)
    # Under Newton's MuJoCo solver the tile's rounded convex hull sinks through
    # boxes; a box is within the 1 mm corner radius of the real shape.
    stage.OverridePrim(f"{path}/Collision").CreateAttribute(
        "physics:approximation", Sdf.ValueTypeNames.Token, custom=False
    ).Set(UsdPhysics.Tokens.boundingCube)


def add_rack(stage, pad_near):
    rack = Usd.Stage.Open(str(RACK))
    extent = UsdGeom.Mesh(rack.GetPrimAtPath("/Rack/Visual")).GetExtentAttr().Get()
    x = pad_near - RACK_TO_PAD_GAP - extent[1][0]
    add_reference(stage, "/Scene/Rack", RACK, (x, 0.0, TABLE_TOP))


def tray_half_length():
    """Largest half extent along x among the tray variants."""
    half = 0.0
    for name in TRAY_VARIANTS:
        tray = Usd.Stage.Open(str(TRAY_DIR / f"tray_{name}.usda"))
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
            tray.GetPrim().GetReferences().AddReference(
                reference_path(TRAY_DIR / f"tray_{name}.usda")
            )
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


def define_camera(stage, path, spec, custom):
    camera = UsdGeom.Camera.Define(stage, path)
    width, height = CAMERA_RESOLUTION
    camera.CreateFocalLengthAttr(spec["focal_length"])
    camera.CreateHorizontalApertureAttr(spec["horizontal_aperture"])
    camera.CreateVerticalApertureAttr(spec["horizontal_aperture"] * height / width)
    camera.CreateClippingRangeAttr(Gf.Vec2f(*CAMERA_CLIPPING_RANGE))
    custom = {"source": spec["source"], "resolution": Gf.Vec2i(width, height), **custom}
    camera.GetPrim().SetCustomDataByKey("camera", custom)
    return camera


def pan_axis_xy(arm, arm_pos):
    """Where the arm's shoulder_pan axis stands in the scene."""
    shoulder = UsdGeom.Xformable(arm.GetPrimAtPath("/so101/Geometry/base/shoulder"))
    axis = shoulder.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    axis = axis.ExtractTranslation()
    return arm_pos[0] + axis[0], arm_pos[1] + axis[1]


def add_cameras(stage, arm, arm_pos, base_bottom_z):
    """gripper_cam at the wrist webcam's lens and side_cam above the work area.

    USD cameras look down their -z with +y up, as Newton's tiled camera does,
    and the webcam's frame is already a camera frame.
    """
    wrist = arm.GetDefaultPrim().GetCustomDataByKey("wrist_camera")
    define_camera(stage, f"/Scene/SO101/{wrist['prim']}/gripper_cam", wrist, {})

    anchor = Gf.Vec3d(*pan_axis_xy(arm, arm_pos), base_bottom_z)
    position = anchor + SIDE_CAMERA["position_from_pan_axis_m"]
    pose = look_at(position, anchor + SIDE_CAMERA["look_at_from_pan_axis_m"])
    side = define_camera(
        stage,
        "/Scene/side_cam",
        SIDE_CAMERA,
        {
            "position_jitter_m": SIDE_CAMERA["position_jitter_m"],
            "rotation_jitter_rad": SIDE_CAMERA["rotation_jitter_rad"],
        },
    )
    side.AddTransformOp().Set(pose)
    add_side_camera_body(stage, pose)
    side.GetPrim().SetCustomDataByKey(
        "camera:placement_in_box", side_camera_placement(pose)
    )


def side_camera_placement(pose):
    """Where to set the C920 and its stand up in the real box, measured from
    the box's open front edge, its left inner wall and its floor (the arm's
    left, +y, looking in from the front), in meters and degrees."""
    front, left_wall = -DEPTH / 2, LENGTH / 2 - BOARD
    lens = pose.ExtractTranslation()
    forward = pose.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized()
    post = stand_post_xy(pose)
    aim = lens + forward * ((lens[2] - TABLE_TOP) / -forward[2])
    horizontal = math.hypot(forward[0], forward[1])
    return {
        "lens_from_front_edge_m": lens[0] - front,
        "lens_from_left_inner_wall_m": left_wall - lens[1],
        "lens_above_floor_m": lens[2] - TABLE_TOP,
        "post_center_from_front_edge_m": post[0] - front,
        "post_center_from_left_inner_wall_m": left_wall - post[1],
        "aim_on_floor_from_front_edge_m": aim[0] - front,
        "aim_on_floor_from_left_inner_wall_m": left_wall - aim[1],
        # Heading 0 looks from the front toward the back wall, 90 toward the
        # left wall, -90 toward the right wall.
        "heading_deg": math.degrees(math.atan2(forward[1], forward[0])),
        "tilt_down_deg": math.degrees(math.atan2(-forward[2], horizontal)),
        "roll_deg": 0.0,
    }


def c920_geometry():
    """The C920 model's tripod thread and bounds, in its own camera frame."""
    # Keep the stage referenced; its prims expire when it is collected.
    stage = Usd.Stage.Open(str(C920))
    prim = stage.GetDefaultPrim()
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    bounds = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    return prim.GetCustomDataByKey("webcam")["tripod_mount_m"], bounds


def stand_post_xy(pose):
    """Where the post meets the camera: the tripod thread under its clip."""
    return pose.Transform(c920_geometry()[0])


def look_at(position, target):
    """Camera-to-world matrix looking from position at target, +z up in the
    image, as USD's row-vector matrices have it."""
    forward = (target - position).GetNormalized()
    right = Gf.Cross(forward, Gf.Vec3d(0, 0, 1)).GetNormalized()
    up = Gf.Cross(right, forward)
    return Gf.Matrix4d(*right, 0, *up, 0, *(-forward), 0, *position, 1)


def add_side_camera_body(stage, pose):
    """The C920 at side_cam's pose on a schematic upright stand of boxes: a
    square base plate on the box floor, a square post, and a block under the
    camera's clip where its tripod screw goes. Both the stand and the camera,
    clip included, collide."""
    body = UsdGeom.Xform.Define(stage, "/Scene/C920")
    body.GetPrim().GetReferences().AddReference(reference_path(C920))
    body.AddTransformOp().Set(pose)

    UsdGeom.Xform.Define(stage, "/Scene/C920Stand")
    grey = define_material(stage, "/Scene/Looks/C920Stand", STAND_SRGB_C920, 0.6)
    x, y, top = stand_post_xy(pose)
    block, post = STAND_BLOCK / 2, STAND_POST / 2
    side, thickness = STAND_BASE
    wall = LENGTH / 2 - BOARD
    assert y + side / 2 < wall and x - side / 2 > -DEPTH / 2 + BOARD, (
        "the C920 stand's base does not fit on the box floor"
    )
    boxes = {
        "Block": ((x - block, y - block, top - 2 * block), (x + block, y + block, top)),
        "Post": (
            (x - post, y - post, TABLE_TOP + thickness),
            (x + post, y + post, top - 2 * block),
        ),
        "Base": (
            (x - side / 2, y - side / 2, TABLE_TOP),
            (x + side / 2, y + side / 2, TABLE_TOP + thickness),
        ),
    }
    for name, (lo, hi) in boxes.items():
        add_board(stage, f"/Scene/C920Stand/{name}", lo, hi, grey, collide=True)
    # The camera's own collider, a box around its body along its axes.
    extent = c920_geometry()[1]
    bounds = UsdGeom.Cube.Define(stage, "/Scene/C920Stand/CameraBody")
    bounds.CreateSizeAttr(1.0)
    bounds.CreatePurposeAttr(UsdGeom.Tokens.guide)
    bounds.AddTransformOp().Set(pose)
    bounds.AddTranslateOp().Set(extent.GetMidpoint())
    bounds.AddScaleOp().Set(Gf.Vec3f(*extent.GetSize()))
    UsdPhysics.CollisionAPI.Apply(bounds.GetPrim())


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


def build_preview_rack():
    """scene_rack.usda with the tiles in the rack as a finished hand: on the
    floor against the back wall, the first against the stop, the next against
    it, as the policy leaves them."""
    scene = Usd.Stage.Open(str(OUT_DIR / "scene_rack.usda"))
    task = scene.GetRootLayer().customLayerData["tile_rack"]
    rack = scene.GetPrimAtPath(task["rack"])
    spec = rack.GetCustomDataByKey("tile_rack")
    to_world = UsdGeom.Xformable(rack).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    )
    length, width, thickness = spec["tile_size_m"]
    (ox, oz), (ax, az), (nx, nz) = (
        spec[key] for key in ("floor_origin_xz_m", "floor_along_xz", "floor_normal_xz")
    )
    u = spec["groove_width_m"] - thickness / 2
    x, z = ox + u * ax + length / 2 * nx, oz + u * az + length / 2 * nz
    # The tile's x to the rack's right, its glyph up (y) along the floor's
    # normal and its face (z) up the floor toward the arm.
    # Rows are the images of the axes: USD matrices act on row vectors.
    turn = Gf.Matrix3d(0, -1, 0, nx, 0, nz, -ax, 0, -az)
    orient = Gf.Quatf(to_world.ExtractRotationQuat() * turn.ExtractRotation().GetQuat())

    stage = new_stage("preview_rack.usda", "Scene")
    stage.GetRootLayer().customLayerData = scene.GetRootLayer().customLayerData
    stage.GetDefaultPrim().GetReferences().AddReference("./scene_rack.usda")
    for i, path in enumerate(task["order"]):
        y = spec["stop_face_y_m"] - (i + 0.5) * width
        tile = stage.OverridePrim(path)
        translate = to_world.Transform(Gf.Vec3d(x, y, z))
        tile.CreateAttribute(
            "xformOp:translate", Sdf.ValueTypeNames.Double3, custom=False
        ).Set(translate)
        tile.CreateAttribute(
            "xformOp:orient", Sdf.ValueTypeNames.Quatf, custom=False
        ).Set(orient)
        tile.CreateAttribute(
            "xformOpOrder",
            Sdf.ValueTypeNames.TokenArray,
            variability=Sdf.VariabilityUniform,
        ).Set(["xformOp:translate", "xformOp:orient"])
    save(stage)


def build_lab():
    """Wrappers for Isaac Lab, which spawns the static scene, the arm, each
    tile and the tray as separate assets and drives the arm with its own
    actuators.

    - lab/env_<name>.usda, one per LAB_ENVS: a scene without its physics
      scene, arm and tiles; the box, the pad, the rack if any, the C920 and
      side_cam stay. An invisible PAD_COLLIDER_DEPTH box under the pad's top
      backs its 2 mm collider: under MuJoCo-Warp in Isaac Lab, a tile set down
      on the pad sank through it and the box floor.
    - lab/so101.usda: the arm with the scene's gold PLA, without its MuJoCo
      actuators, so PhysX and Newton get the same Isaac Lab PD drives, and
      without its fixed joint to the world.
    - lab/tile_<name>.usda: each tile with the box collider the scenes use.
    - lab/tray_<variant>.usda: each tray as a kinematic rigid body, so that
      a reset can move it.
    - lab/layout.json: per task, where the scene puts the arm, each tile and
      the tray, and its task spec, read by src/env/lightbox/isaaclab. Isaac
      Lab builds its configs before Kit starts, so they cannot import pxr.
    """
    (OUT_DIR / "lab").mkdir(exist_ok=True)
    for name, (scene_file, inactive) in LAB_ENVS.items():
        write_lab_env(name, scene_file, inactive)

    arm = open_arm()
    stage = new_stage("lab/so101.usda", "so101")
    stage.GetDefaultPrim().GetReferences().AddReference(
        os.path.relpath(SO101, OUT_DIR / "lab")
    )
    gold = Gf.Vec3f(
        *(srgb_to_linear(int(GOLD_SRGB_HEX[i : i + 2], 16) / 255) for i in (1, 3, 5))
    )
    for name in printed_materials(arm):
        stage.OverridePrim(f"/so101/Materials/{name}").CreateAttribute(
            "inputs:diffuseColor", Sdf.ValueTypeNames.Color3f, custom=False
        ).Set(gold)
    stage.OverridePrim("/so101/Physics").SetActive(False)
    # Its world anchor was authored with the arm at the origin; Isaac Lab places
    # the arm per environment and fixes the root itself (fix_root_link).
    stage.OverridePrim("/so101/Geometry/base/PhysicsFixedJoint").SetActive(False)
    save(stage)

    tiles = {"dragon_red": MAHJONG, "dragon_green": MAHJONG_FA}
    tiles |= {name: TILES_DIR / f"{name}.usda" for name in SELECT_TILES}
    for name, asset in tiles.items():
        stage = new_stage(f"lab/tile_{name}.usda", "Mahjong")
        stage.GetDefaultPrim().GetReferences().AddReference(
            os.path.relpath(asset, OUT_DIR / "lab")
        )
        stage.OverridePrim("/Mahjong/Collision").CreateAttribute(
            "physics:approximation", Sdf.ValueTypeNames.Token, custom=False
        ).Set(UsdPhysics.Tokens.boundingCube)
        save(stage)

    for variant in TRAY_VARIANTS:
        stage = new_stage(f"lab/tray_{variant}.usda", "Tray")
        tray = stage.GetDefaultPrim()
        tray.GetReferences().AddReference(
            os.path.relpath(TRAY_DIR / f"tray_{variant}.usda", OUT_DIR / "lab")
        )
        UsdPhysics.RigidBodyAPI.Apply(tray).CreateKinematicEnabledAttr(True)
        save(stage)
    write_lab_layout()


def write_lab_env(name, scene_file, inactive):
    stage = new_stage(f"lab/env_{name}.usda", "Env")
    stage.GetDefaultPrim().GetReferences().AddReference(f"../{scene_file}")
    for prim in inactive:
        stage.OverridePrim(f"/Env/{prim}").SetActive(False)
    # Keep the stage referenced; its prims expire when it is collected.
    scene = Usd.Stage.Open(str(OUT_DIR / scene_file))
    pad = scene.GetPrimAtPath("/Scene/FoamPad")
    x, y, z = (
        UsdGeom.Xformable(pad).ComputeLocalToWorldTransform(0).ExtractTranslation()
    )
    top = z + PAD_SIZE[2]
    backing = UsdGeom.Cube.Define(stage, "/Env/PadCollider")
    backing.CreateSizeAttr(1.0)
    backing.CreatePurposeAttr(UsdGeom.Tokens.guide)
    backing.AddTranslateOp().Set(Gf.Vec3d(x, y, top - PAD_COLLIDER_DEPTH / 2))
    backing.AddScaleOp().Set(Gf.Vec3f(PAD_SIZE[0], PAD_SIZE[1], PAD_COLLIDER_DEPTH))
    UsdPhysics.CollisionAPI.Apply(backing.GetPrim())
    save(stage)


def _json_value(value):
    """customLayerData values as JSON: USD arrays and vectors become lists."""
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    if isinstance(value, (str, bool, int, float)):
        return value
    return [_json_value(v) for v in value]


def _lab_pose(prim):
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
    quat = matrix.RemoveScaleShear().ExtractRotationQuat()
    return {
        "pos": list(matrix.ExtractTranslation()),
        "rot": [*quat.GetImaginary(), quat.GetReal()],  # (x, y, z, w)
    }


def lab_cameras():
    """The scenes' two cameras, by where Isaac Lab finds or puts them: side_cam
    stays in lab/env_<name>.usda; gripper_cam goes under the arm's webcam, whose
    frame is already a camera frame, as build_scene puts it."""
    arm = open_arm()  # keep the stage referenced while reading its prims
    wrist = arm.GetDefaultPrim().GetCustomDataByKey("wrist_camera")
    width, height = CAMERA_RESOLUTION
    return {
        "resolution": [width, height],
        "clipping_range": list(CAMERA_CLIPPING_RANGE),
        "side_cam": {"prim": "Env/side_cam"},
        "gripper_cam": {
            "prim": f"Robot/{wrist['prim']}/gripper_cam",
            "focal_length": wrist["focal_length"],
            "horizontal_aperture": wrist["horizontal_aperture"],
            "vertical_aperture": wrist["horizontal_aperture"] * height / width,
        },
    }


def write_lab_layout():
    tile_names = {"/Scene/Mahjong": "dragon_red", "/Scene/Mahjong2": "dragon_green"}
    tile_names |= {path: name for name, path in TILE_PATHS.items()}
    tile_names |= {path: name for name, path in REACH_PATHS.items()}
    layout = {"tile_names": tile_names, "cameras": lab_cameras()}
    arm = open_arm()  # keep the stage referenced while reading its prims
    for task, (scene_file, key, tray) in LAB_TASKS.items():
        # Keep the stage referenced; its prims expire when it is collected.
        scene = Usd.Stage.Open(str(OUT_DIR / scene_file))
        if tray:
            scene.SetEditTarget(scene.GetSessionLayer())
            prim = scene.GetPrimAtPath("/Scene/Tray")
            prim.GetVariantSet("tray").SetVariantSelection(tray)
        data = scene.GetRootLayer().customLayerData
        arm_pose = _lab_pose(scene.GetPrimAtPath("/Scene/SO101"))
        entry = {
            "scene": scene_file,
            "env": f"env_{'rack' if scene.GetPrimAtPath('/Scene/Rack') else 'open'}.usda",
            "table_top_z_m": data["table_top_z_m"],
            "pan_axis_xy_m": list(pan_axis_xy(arm, arm_pose["pos"])),
            "arm": arm_pose,
        }
        if tray:
            spec = _json_value(dict(prim.GetCustomDataByKey("tile_tray")))
            paths = ["/Scene/Mahjong"]
            entry["tray"] = {
                "variant": tray,
                **_lab_pose(prim),
                "randomization": _json_value(
                    dict(prim.GetCustomDataByKey("tray_randomization"))
                ),
            }
        else:
            spec = _json_value(dict(data[key]))
            paths = spec.get("tiles", spec.get("order", ["/Scene/Mahjong"]))
        if "rack" in spec:
            rack = scene.GetPrimAtPath(spec["rack"])
            entry["rack"] = {
                **_lab_pose(rack),
                "spec": _json_value(dict(rack.GetCustomDataByKey("tile_rack"))),
            }
        entry["task"] = spec
        entry["tiles"] = {
            tile_names[path]: _lab_pose(scene.GetPrimAtPath(path)) for path in paths
        }
        layout[task] = entry
    path = OUT_DIR / "lab/layout.json"
    path.write_text(json.dumps(layout, indent=2) + "\n")
    print(f"Wrote {path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_lightbox()
    build_foam_pad()
    build_scene()
    build_scene("scene_stand.usda", task="stand")
    build_scene("scene_hand.usda", task="hand")
    build_scene("scene_rack_one.usda", task="rack_one")
    build_scene("scene_rack.usda", task="rack")
    build_scene("scene_pick.usda", task="pick")
    build_scene("scene_sequence.usda", task="sequence")
    build_scene("scene_reach.usda", task="reach")
    build_scene("scene_reach_single.usda", task="reach_single")
    build_preview()
    build_preview_rack()
    build_lab()


if __name__ == "__main__":
    main()
