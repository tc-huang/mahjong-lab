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
"""Build a 3D-printable mahjong rack as STL and as simulation USD.

A low, open-topped groove that holds tiles standing on their short end in a
row, glyphs toward the player, like a hand, after the large-tile racks sold
for mahjong: a floor, a short front lip and a back wall. It is sized for the
SO-101 rather than for a person:

- The groove floor slopes down toward the back wall by LEAN, so a tile set
  down upright tips back onto its bottom face and rests leaning LEAN, glyph
  turned a little up. Every tile ends in the same pose instead of rocking
  between the walls.
- Both walls stay well below the tile's 29 mm: the gripper holds a tile by
  the top of its face and back, and its fingertips, in front of and behind
  the tile, must clear the walls with the tile down on the floor.
- The groove is the tile's 17 mm thickness plus CLEARANCE each side, with a
  45-degree lead-in at the top of both walls, which catch a tile let go a few
  millimeters off.
- A stop closes the groove's left end as seen from the player, +y; a tile
  slid left in the groove squares up against it or against the tile before.
  It stands STOP_HEIGHT tall, well above the walls, so that a tile pushed at
  its middle cannot roll over it. The right end is open.
- The rack is low: near the arm's base the top-down reach falls off with
  height, and the rack sits between the base and the foam pad.

Rack frame: origin at the center of the underside, +z up, +x from the player
side (the front lip) toward the back wall, the groove along y, the stop at +y.
The STL is in millimeters, the USD in meters: a static prop with the printed
mesh for looks and box colliders, some turned about y to follow the slope.

Usage:
    uv run scripts/lightbox/build_rack.py                          # v0's, 6 slots
    uv run scripts/lightbox/build_rack.py --slots 7 --name rack7   # v1's
"""

import argparse
import math
from pathlib import Path

import manifold3d as mf
import numpy as np
from build_trays import (
    PLA_BLACK_ROUGHNESS,
    PLA_BLACK_SRGB,
    PLA_DENSITY,
    TILE,
    bind_pla_physics,
    foot_recesses,
    srgb_to_linear,
    write_stl,
)
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

OUT_DIR = Path(__file__).resolve().parents[2] / "assets/objects/rack"

NAME = "rack"  # the output's file names, by default
# Millimeters and degrees from here on, except in the USD writer.
LEAN = 10.0
CLEARANCE = 2.0  # between the tile and each wall, at the floor
GROOVE = TILE[2] + 2 * CLEARANCE
SLOTS = 6  # tiles the groove holds, by default
# Wall heights above the floor, along the floor's normal, and their
# thicknesses at the top. The back wall is a wedge, thicker at its foot.
LIP_HEIGHT = 5.0
BACK_HEIGHT = 12.0
LIP_TOP = 3.0
BACK_TOP = 4.0
LEAD_IN = 1.5  # 45-degree chamfer at the inner top edge of both walls
FLOOR = 3.0  # floor thickness at the back wall's foot, the thinnest point
STOP = 5.0  # thickness of the end stop along the groove
STOP_HEIGHT = 22.0  # above the underside; the walls reach 14.8
FOOT_INSET = 8.0  # from the rack's ends to the feet's centers


def profile():
    """The rack's cross-section in the x-z plane, before centering.

    Returns (box, groove, frame): the outline's x range and height; the
    polygon, counterclockwise, cut out of it for the groove and the space
    above the lower lip; and the groove frame as (origin, along, normal): the
    groove's front foot, the unit vector down the floor toward the back wall,
    and the floor's unit normal.
    """
    t = math.radians(LEAN)
    along = np.array([math.cos(t), -math.sin(t)])
    normal = np.array([math.sin(t), math.cos(t)])
    back_foot = np.array([0.0, FLOOR])
    front_foot = back_foot - GROOVE * along
    back_top = back_foot + BACK_HEIGHT * normal
    lip_top = front_foot + LIP_HEIGHT * normal
    back_x, front_x = back_top[0] + BACK_TOP, lip_top[0] - LIP_TOP
    height = back_top[1]
    # Reaches past the outline so that no face of the cut lies on it.
    above, before = height + 1.0, front_x - 1.0
    groove = [
        (before, lip_top[1]),
        tuple(lip_top - (LEAD_IN, 0.0)),
        tuple(lip_top - LEAD_IN * normal),
        tuple(front_foot),
        tuple(back_foot),
        tuple(back_top - LEAD_IN * normal),
        tuple(back_top + (LEAD_IN, 0.0)),
        (back_top[0] + LEAD_IN, above),
        (before, above),
    ]
    return (front_x, back_x, height), groove, (front_foot, along, normal)


def along_y(section, y0, y1):
    """Extrude an x-z section from y0 to y1."""
    # Drawn in x-y and extruded along z, then turned by an exact matrix: with
    # rotate(), sine and cosine rounding splits faces into slivers.
    return mf.Manifold.extrude(section, y1 - y0).transform(
        [[1, 0, 0, 0], [0, 0, -1, y1], [0, 1, 0, 0]]
    )


def groove_length(slots):
    return slots * TILE[1] + 4.0


def rack(slots=SLOTS):
    (front_x, back_x, height), groove, (origin, along, normal) = profile()
    center_x = (front_x + back_x) / 2
    groove = [(x - center_x, z) for x, z in groove]
    origin = origin - (center_x, 0.0)
    depth = back_x - front_x
    length = groove_length(slots) + STOP
    y0, y_stop = -length / 2, length / 2 - STOP

    solid = mf.Manifold.cube((depth, length, height)).translate(
        (-depth / 2, -length / 2, 0)
    )
    solid += mf.Manifold.cube((depth, STOP, STOP_HEIGHT)).translate(
        (-depth / 2, y_stop, 0)
    )
    # The cut runs out through the open right end; the stop is what it leaves.
    solid -= along_y(mf.CrossSection([groove]), y0 - 1.0, y_stop)
    feet = [(0.0, sy * (length / 2 - FOOT_INSET)) for sy in (-1, 1)]
    feet += [(0.0, sy * length / 6) for sy in (-1, 1)]
    solid -= foot_recesses(feet)

    colliders = groove_colliders(origin, y0, y_stop)
    colliders.append(
        (
            (-depth / 2, y_stop, 0.0),
            (depth / 2, length / 2, STOP_HEIGHT),
            0.0,
            (0.0, 0.0),
        )
    )
    spec = {
        "lean_deg": LEAN,
        "clearance_m": CLEARANCE / 1000,
        "groove_width_m": GROOVE / 1000,
        # The groove's front foot in the rack frame (x, z), the floor's
        # direction toward the back wall and its normal, all in the x-z plane.
        "floor_origin_xz_m": Gf.Vec2d(*(origin / 1000)),
        "floor_along_xz": Gf.Vec2d(*along),
        "floor_normal_xz": Gf.Vec2d(*normal),
        "groove_y_range_m": Gf.Vec2d(y0 / 1000, y_stop / 1000),
        "stop_face_y_m": y_stop / 1000,
        "lip_height_m": LIP_HEIGHT / 1000,
        "back_wall_height_m": BACK_HEIGHT / 1000,
        "height_m": height / 1000,
        "stop_height_m": STOP_HEIGHT / 1000,
        "tile_size_m": Gf.Vec3d(*(v / 1000 for v in TILE)),
        "slots": slots,
    }
    return solid, colliders, spec


def groove_colliders(origin, y0, y1):
    """Boxes for the floor, the lip and the back wall, in the groove frame.

    Each is (lo, hi, angle, pivot): an axis-aligned box in the frame whose
    origin is the groove's front foot, x down the floor and z along its
    normal, turned about y by angle degrees and moved to pivot (x, z). The
    lead-ins are boxes turned a further 45 degrees whose faces lie on them.
    """
    base = 8.0  # the boxes reach this far below the floor
    c = LEAD_IN
    diagonal = c * math.sqrt(2)
    pivot = tuple(origin)
    boxes = [
        # Floor, lip and back wall, each short of its lead-in.
        ((-LIP_TOP, y0, -base), (GROOVE + BACK_TOP, y1, 0.0), LEAN, pivot),
        ((-LIP_TOP, y0, 0.0), (0.0, y1, LIP_HEIGHT - c), LEAN, pivot),
        ((-LIP_TOP, y0, LIP_HEIGHT - c), (-c, y1, LIP_HEIGHT), LEAN, pivot),
        ((GROOVE, y0, 0.0), (GROOVE + BACK_TOP, y1, BACK_HEIGHT - c), LEAN, pivot),
        (
            (GROOVE + c, y0, BACK_HEIGHT - c),
            (GROOVE + BACK_TOP, y1, BACK_HEIGHT),
            LEAN,
            pivot,
        ),
    ]
    # A lead-in box: one face on the chamfer, as deep as half its diagonal,
    # which keeps it inside the wall.
    t = math.radians(LEAN)
    rot = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
    for corner, sign, height in ((0.0, -1, LIP_HEIGHT), (GROOVE, 1, BACK_HEIGHT)):
        # Chamfer midpoint in the groove frame, and the inward normal.
        mid = np.array([corner + sign * c / 2, height - c / 2])
        inward = np.array([sign, -1.0]) / math.sqrt(2)
        center = mid + inward * diagonal / 4
        world = origin + rot @ center
        # The box's x along the chamfer, 45 degrees off the floor.
        angle = LEAN + (45.0 if sign < 0 else -45.0)
        half = (diagonal / 2, diagonal / 4)
        boxes.append(
            ((-half[0], y0, -half[1]), (half[0], y1, half[1]), angle, tuple(world))
        )
    return boxes


def write_usd(tri, colliders, spec, name=NAME):
    path = OUT_DIR / f"{name}.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Rack")
    stage.SetDefaultPrim(root.GetPrim())

    # Static, as the trays are: see scripts/lightbox/build_trays.py.
    mass = tri.volume * 1e-9 * PLA_DENSITY
    root.GetPrim().SetCustomDataByKey(
        "tile_rack",
        {
            **spec,
            "material": "Bambu Lab PLA Basic Black (10101); sRGB #262626 is an estimate",
            "mass_kg": mass,
            "stl": f"{name}.stl",
        },
    )

    material = UsdShade.Material.Define(stage, "/Rack/Looks/PLABlack")
    shader = UsdShade.Shader.Define(stage, "/Rack/Looks/PLABlack/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*(srgb_to_linear(c) for c in PLA_BLACK_SRGB))
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(PLA_BLACK_ROUGHNESS)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    # Flat faces only, so flat shading from per-face vertices.
    faces = tri.faces
    points = [Gf.Vec3f(*(v / 1000)) for v in tri.vertices[faces.flatten()]]
    visual = UsdGeom.Mesh.Define(stage, "/Rack/Visual")
    visual.CreatePointsAttr(points)
    normals = np.repeat(tri.face_normals, 3, axis=0)
    visual.CreateNormalsAttr([Gf.Vec3f(*n) for n in normals])
    visual.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    visual.CreateFaceVertexCountsAttr([3] * len(faces))
    visual.CreateFaceVertexIndicesAttr(list(range(len(points))))
    visual.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    visual.CreateExtentAttr(UsdGeom.Mesh.ComputeExtent(points))
    UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(material)

    boxes = []
    for i, (lo, hi, angle, pivot) in enumerate(colliders):
        collider = UsdGeom.Mesh.Define(stage, f"/Rack/Collision/Box{i:02d}")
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
            collider.AddTranslateOp().Set(
                Gf.Vec3d(pivot[0] / 1000, 0.0, pivot[1] / 1000)
            )
            collider.AddRotateYOp().Set(angle)
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr(
            UsdPhysics.Tokens.boundingCube
        )
    bind_pla_physics(stage, "/Rack/Physics/PLA", boxes)

    path.write_text(stage.GetRootLayer().ExportToString().rstrip() + "\n")
    return mass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--slots", type=int, default=SLOTS, help="tiles the groove holds"
    )
    parser.add_argument("--name", default=NAME, help="the STL's and USD's file name")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    solid, colliders, spec = rack(args.slots)
    stl = OUT_DIR / f"{args.name}.stl"
    tri = write_stl(solid, stl)
    mass = write_usd(tri, colliders, spec, args.name)
    size = tri.bounds[1] - tri.bounds[0]
    print(
        f"{args.name}: {size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} mm, "
        f"{len(tri.faces)} triangles, {mass * 1000:.0f} g, "
        f"{stl.stat().st_size / 1024:.0f} KiB STL"
    )


if __name__ == "__main__":
    main()
