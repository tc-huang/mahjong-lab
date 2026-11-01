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
# dependencies = ["manifold3d==3.5.4", "numpy", "scipy", "trimesh==4.11.1", "usd-core==25.11"]
# ///
"""Build 3D-printable mahjong placement trays as STL and as simulation USD.

Each tray has one pocket that takes a flat, face-up 22 x 29 x 17 mm tile with
a set clearance per side and straight walls: no lead-in chamfer, so a tile
released off target perches on the rim instead of sliding in, and success
reflects where the policy let go.

- tray_rect_5x3mm: a tile-shaped 39 x 28 mm pocket, 5 mm clearance along the
  tile's long side and 3 mm across it. At 28 mm the pocket is narrower than
  the tile is long, so a tile turned 90 degrees cannot drop in, and yaw is
  bounded to about 13 degrees. Two finger reliefs take a gripper that holds
  the tile across its 22 mm width.
  The reliefs stop 4 mm above the pocket floor, so the gripper's fingertips
  must stay at least that high on the tile, and a tile turned far enough for a
  corner to reach a relief rests on its ledge, tilted, instead of on the floor.
- tray_round_5mm: a 46.4 mm round pocket, 5 mm beyond the tile's diagonal,
  that bounds position only; the tile
  can sit at any yaw, and the space beside its long sides takes the fingers.

The STL files are in millimeters, ready for slicing. The USD files are in
meters: a static prop with the printed mesh for looks and axis-aligned box
colliders, since Newton's MuJoCo solver let a tile sink through convex hulls.

Tray frame: origin at the center of the underside, +z up, pocket long axis
along x.

Usage:
    uv run scripts/lightbox/build_trays.py
"""

import math
from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

OUT_DIR = Path(__file__).resolve().parents[2] / "assets/objects/tray"

# Millimeters from here on, except in the USD writer.
TILE = (29.0, 22.0, 17.0)  # long, short, thickness; lying flat, face up
# Sized to the SO-101's open-loop placement error (STS3215 backlash), not
# print tolerance; asymmetric because a symmetric 5 mm let a 90-degree tile
# drop in. See "Design rationale" in assets/objects/tray/README.md.
RECT_CLEARANCE = (5.0, 3.0)  # along, across the tile's long side
ROUND_CLEARANCE = 5.0
FLOOR = 3.0
DEPTH = 8.0
HEIGHT = FLOOR + DEPTH
TOP_CHAMFER = 1.0
RIM_BREAK = 0.4  # edge break for a clean print, too small to guide a tile
RIM = 8.0  # wall from the pocket to the outer edge; see README for the sizing
RELIEF_BACK_WALL = 4.0  # wall left behind a finger relief
FOOT = (8.0, 1.0)  # diameter, depth of recesses for silicone bumper feet
FOOT_INSET = 6.0  # from the outer edge to a foot's center
# Width along the pocket, reach beyond the wall, height of the ledge above the
# pocket floor. The ledge exists because a full-depth relief let a turned
# tile's corner settle at the seated height; see README for the failure mode.
FINGER_RELIEF = (14.0, 6.0, 4.0)
SEGMENTS = 96

# Bambu Lab PLA Basic Black (10101) is #000000 in Bambu's table, but a zero
# albedo does not exist; #262626 with some gloss is an estimate of the print.
PLA_BLACK_SRGB = (0.149, 0.149, 0.149)
PLA_BLACK_ROUGHNESS = 0.35
# PLA Basic's 1.24 g/cm^3 by ISO 1183, a typical value from Bambu's
# Technical Data Sheet V3.0 (see assets/objects/tray/README.md). It is
# the material's density: a print has voids even at 100% infill, so it
# weighs a little less.
PLA_DENSITY = 1240.0  # kg/m^3
# Printed PLA against a tile, not measured yet: the middle of the dry
# PLA-on-steel coefficients Stoimenov et al. (Tribology in Industry 46(1),
# 2024) measured, static 0.20 to 0.30 and kinetic 0.14 to 0.23, taken low
# rather than high. Why, and when to measure instead:
# assets/robots/so_follower/README.md, "Jaw friction".
PLA_FRICTION = {"static": 0.25, "dynamic": 0.2}
# PhysX's combine mode for a PLA material; see bind_pla_physics.
PLA_FRICTION_COMBINE = "min"


def bind_pla_physics(stage, path, colliders):
    """Define a physics material with PLA_FRICTION at path and bind colliders to it.

    The colliders get MuJoCo geom priority 1 and the material PhysX's "min"
    combine mode, as the arm's jaws have: against a tile, whose own friction
    is higher, both simulators then take PLA_FRICTION, where by default
    MuJoCo would take the larger of the two and PhysX their average.
    """
    material = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(PLA_FRICTION["static"])
    api.CreateDynamicFrictionAttr(PLA_FRICTION["dynamic"])
    material.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
    material.GetPrim().CreateAttribute(
        "physxMaterial:frictionCombineMode",
        Sdf.ValueTypeNames.Token,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set(PLA_FRICTION_COMBINE)
    for collider in colliders:
        UsdShade.MaterialBindingAPI.Apply(collider).Bind(
            material, UsdShade.Tokens.fallbackStrength, "physics"
        )
        collider.AddAppliedSchema("MjcCollisionAPI")
        collider.CreateAttribute(
            "mjc:priority",
            Sdf.ValueTypeNames.Int,
            custom=False,
            variability=Sdf.VariabilityUniform,
        ).Set(1)


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rounded_rect(length, width, radius):
    core = mf.CrossSection.square((length - 2 * radius, width - 2 * radius), True)
    return core.offset(radius, mf.JoinType.Round, circular_segments=SEGMENTS)


def prism(section, z0, z1):
    return mf.Manifold.extrude(section, z1 - z0).translate((0, 0, z0))


def chamfered_body(outline):
    """Solid of the outline, height HEIGHT, with a 45-degree top-edge chamfer."""
    lower = prism(outline, 0.0, HEIGHT - TOP_CHAMFER)
    top = prism(outline.offset(-TOP_CHAMFER, mf.JoinType.Round), HEIGHT - 0.01, HEIGHT)
    return mf.Manifold.hull(lower + top)


def pocket_cut(section):
    """Pocket from the floor up, with a small edge break at the rim."""
    body = prism(section, FLOOR, HEIGHT - RIM_BREAK + 0.01)
    rim = mf.Manifold.hull(
        prism(section, HEIGHT - RIM_BREAK, HEIGHT - RIM_BREAK + 0.01)
        + prism(section.offset(RIM_BREAK, mf.JoinType.Round), HEIGHT, HEIGHT + 1.0)
    )
    return body + rim


def foot_recesses(points):
    cut = mf.Manifold()
    for x, y in points:
        cut += mf.Manifold.cylinder(
            FOOT[1] + 0.01, FOOT[0] / 2, circular_segments=48
        ).translate((x, y, -0.01))
    return cut


def box(lo, hi):
    size = [b - a for a, b in zip(lo, hi, strict=True)]
    return mf.Manifold.cube(size).translate(lo)


def rect_tray():
    pocket = (TILE[0] + 2 * RECT_CLEARANCE[0], TILE[1] + 2 * RECT_CLEARANCE[1])
    width, reach, ledge = FINGER_RELIEF
    outer = (
        pocket[0] + 2 * RIM,
        2 * max(pocket[1] / 2 + RIM, pocket[1] / 2 + reach + RELIEF_BACK_WALL),
    )
    solid = chamfered_body(rounded_rect(*outer, 5.0))
    solid -= pocket_cut(rounded_rect(*pocket, 3.0))
    for sign in (-1, 1):
        y0, y1 = sorted((sign * (pocket[1] / 2 - 1.0), sign * (pocket[1] / 2 + reach)))
        solid -= box((-width / 2, y0, FLOOR + ledge), (width / 2, y1, HEIGHT + 1.0))
    feet = [
        (sx * (outer[0] / 2 - FOOT_INSET), sy * (outer[1] / 2 - FOOT_INSET))
        for sx in (-1, 1)
        for sy in (-1, 1)
    ]
    solid -= foot_recesses(feet)

    hx, hy = outer[0] / 2, outer[1] / 2
    px, py = pocket[0] / 2, pocket[1] / 2
    ry = py + reach
    colliders = [
        ((-hx, -hy, 0), (hx, hy, FLOOR)),
        ((-hx, -hy, FLOOR), (-px, hy, HEIGHT)),
        ((px, -hy, FLOOR), (hx, hy, HEIGHT)),
    ]
    for sign in (-1, 1):
        for x0, x1, inner in (
            (-px, -width / 2, py),
            (width / 2, px, py),
            (-width / 2, width / 2, ry),
        ):
            y0, y1 = sorted((sign * inner, sign * hy))
            colliders.append(((x0, y0, FLOOR), (x1, y1, HEIGHT)))
        y0, y1 = sorted((sign * py, sign * ry))
        colliders.append(((-width / 2, y0, FLOOR), (width / 2, y1, FLOOR + ledge)))
    pocket_spec = {
        "shape": "rectangle",
        "size_m": Gf.Vec2d(*(v / 1000 for v in pocket)),
        "clearance_m": Gf.Vec2d(*(v / 1000 for v in RECT_CLEARANCE)),
    }
    return solid, [(lo, hi, 0.0) for lo, hi in colliders], pocket_spec


def round_tray():
    radius = math.hypot(TILE[0], TILE[1]) / 2 + ROUND_CLEARANCE
    outer = radius + RIM
    solid = chamfered_body(mf.CrossSection.circle(outer, SEGMENTS))
    solid -= pocket_cut(mf.CrossSection.circle(radius, SEGMENTS))
    feet = [
        ((outer - FOOT_INSET) * math.cos(a), (outer - FOOT_INSET) * math.sin(a))
        for a in np.radians([45, 135, 225, 315])
    ]
    solid -= foot_recesses(feet)

    # A ring of boxes whose inner faces are tangent to the pocket circle.
    ring = 32
    half_chord = outer * math.tan(math.pi / ring) * 1.05
    colliders = [((-outer, -outer, 0.0), (outer, outer, FLOOR), 0.0)]
    for i in range(ring):
        angle = 360.0 * i / ring
        colliders.append(
            ((radius, -half_chord, FLOOR), (outer, half_chord, HEIGHT), angle)
        )
    pocket_spec = {
        "shape": "circle",
        "diameter_m": 2 * radius / 1000,
        "clearance_m": Gf.Vec2d(ROUND_CLEARANCE / 1000, ROUND_CLEARANCE / 1000),
    }
    return solid, colliders, pocket_spec


def write_stl(solid, path):
    mesh = solid.to_mesh()
    tri = trimesh.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts, process=True)
    assert tri.is_watertight, f"{path.name} is not watertight"
    tri.export(path)
    return tri


def write_usd(name, tri, colliders, pocket_spec):
    path = OUT_DIR / f"{name}.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Tray")
    stage.SetDefaultPrim(root.GetPrim())

    # Static, not a rigid body: USD 25.05's UsdPhysics.LoadUsdPhysicsFromRange,
    # which Newton uses, segfaults intermittently on a rigid body with this
    # many colliders. The printed tray weighs about 60 g on rubber feet, so a
    # fixed tray is a fair stand-in; move it by its transform to randomize.
    mass = tri.volume * 1e-9 * PLA_DENSITY
    root.GetPrim().SetCustomDataByKey(
        "tile_tray",
        {
            "pocket": pocket_spec,
            "pocket_depth_m": DEPTH / 1000,
            "floor_m": FLOOR / 1000,
            "tile_size_m": Gf.Vec3d(*(v / 1000 for v in TILE)),
            # Success: every tile corner inside the pocket outline, the tile's
            # center at this height in the tray frame, and the tile flat.
            "seated_tile_center_z_m": (FLOOR + TILE[2] / 2) / 1000,
            "seated_height_tolerance_m": 0.001,
            "max_tilt_deg": 5.0,
            "material": "Bambu Lab PLA Basic Black (10101); sRGB #262626 is an estimate",
            "mass_kg": mass,
            "stl": f"{name}.stl",
        },
    )

    material = UsdShade.Material.Define(stage, "/Tray/Looks/PLABlack")
    shader = UsdShade.Shader.Define(stage, "/Tray/Looks/PLABlack/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*(srgb_to_linear(c) for c in PLA_BLACK_SRGB))
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(PLA_BLACK_ROUGHNESS)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    # Smooth the curved walls but keep the chamfers and floor crisp.
    smooth = trimesh.graph.smooth_shade(tri, angle=math.radians(30))
    visual = UsdGeom.Mesh.Define(stage, "/Tray/Visual")
    points = [Gf.Vec3f(*(v / 1000)) for v in smooth.vertices]
    visual.CreatePointsAttr(points)
    visual.CreateNormalsAttr([Gf.Vec3f(*n) for n in smooth.vertex_normals])
    visual.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    visual.CreateFaceVertexCountsAttr([3] * len(smooth.faces))
    visual.CreateFaceVertexIndicesAttr(smooth.faces.flatten().tolist())
    visual.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    visual.CreateExtentAttr(UsdGeom.Mesh.ComputeExtent(points))
    UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(material)

    boxes = []
    for i, (lo, hi, angle) in enumerate(colliders):
        collider = UsdGeom.Mesh.Define(stage, f"/Tray/Collision/Box{i:02d}")
        boxes.append(collider.GetPrim())
        (x0, y0, z0), (x1, y1, z1) = [[v / 1000 for v in p] for p in (lo, hi)]
        corners = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
        collider.CreatePointsAttr([Gf.Vec3f(*c) for c in corners])
        collider.CreateFaceVertexCountsAttr([4] * 6)
        collider.CreateFaceVertexIndicesAttr(
            [0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3]
        )
        collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
        if angle:
            collider.AddRotateZOp().Set(angle)
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr(
            UsdPhysics.Tokens.boundingCube
        )
    bind_pla_physics(stage, "/Tray/Physics/PLA", boxes)

    path.write_text(stage.GetRootLayer().ExportToString().rstrip() + "\n")
    return mass


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, build in (("tray_rect_5x3mm", rect_tray), ("tray_round_5mm", round_tray)):
        solid, colliders, pocket_spec = build()
        stl = OUT_DIR / f"{name}.stl"
        tri = write_stl(solid, stl)
        mass = write_usd(name, tri, colliders, pocket_spec)
        size = tri.bounds[1] - tri.bounds[0]
        print(
            f"{name}: {size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} mm, "
            f"{len(tri.faces)} triangles, {mass * 1000:.0f} g, "
            f"{stl.stat().st_size / 1024:.0f} KiB STL"
        )


if __name__ == "__main__":
    main()
