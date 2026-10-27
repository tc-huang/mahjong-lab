# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["manifold3d==3.5.4", "numpy", "trimesh==4.11.1"]
# ///
"""Build the printed props for the tilt test in README_zh_hant.md, which
measures the friction between the SO follower's PLA jaws and a mahjong tile.

The gripper closes across the tile's width (src/mahjong_lab/scripted/
grasp.py, as v0's did), so the jaws touch its two side faces, height by thickness.
In the test the tile stands on one of them on a PLA coupon, its height along
the slope. Its center of mass is then half its width up, and it tips over
the downhill edge only past tan(theta) = (height / 2) / (width / 2): it
slides first for any friction below that, TIP_TAN_UNLOADED.

- friction_coupon.stl: COUPON_SIZE square, COUPON_THICKNESS thick. Square,
  so one print gives both layer-line directions by turning it a quarter
  turn on the board; small enough to print standing on an edge, so its big
  face can be a wall with layer lines like the jaws'. The tile starts a
  margin in from the uphill edge and can slide on for about its own height.
- friction_load_cap.stl: a cap over the tile's upper side face, whose well
  takes coins or nuts to raise the normal force. It prints as it sits, the
  pocket's ceiling bridging the tile's thickness.

These are the props' own dimensions; none of them enters the friction.
The tile's come from assets/objects/mahjong/metadata.json.

Outputs, in experiments/todo/friction/, generated and gitignored:
- friction_coupon.stl, friction_load_cap.stl, in millimeters.

Usage:
    uv run experiments/todo/friction/build_friction_props.py
"""

import json
from pathlib import Path

# manifold3d, numpy and trimesh are imported where used, so that
# friction_from_angles.py can take the geometry below without them.
ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent
TILE = json.loads((ROOT / "assets/objects/mahjong/metadata.json").read_text())
TILE_WIDTH, TILE_HEIGHT, TILE_THICKNESS = TILE["dimensions_mm_xyz"]
TILE_MASS_G = TILE["mass_g"]

TIP_TAN_UNLOADED = (TILE_HEIGHT / 2) / (TILE_WIDTH / 2)

COUPON_SIZE = 64.0
COUPON_THICKNESS = 4.0
COUPON_CORNER = 3.0

# The pocket's play around the tile, per side, and the skirt's depth over it:
# shallow enough to stay well clear of the coupon below.
CAP_CLEARANCE = 0.3
CAP_SKIRT_DEPTH = 5.0
CAP_WALL = 1.6
CAP_FLOOR = 2.0
CAP_WELL_INNER = (40.0, 30.0)
CAP_WELL_HEIGHT = 6.0
# Height above the coupon of the cap's well rim: an upper bound on the height
# of a load that does not stand above it.
CAP_RIM_HEIGHT = TILE_WIDTH + CAP_FLOOR + CAP_WELL_HEIGHT


def tip_tan(load_g, load_height=CAP_RIM_HEIGHT):
    """tan of the slope at which the tile, standing on a side face with a
    load_g load (cap included) at load_height mm, tips over its downhill
    edge. The load is taken at the rim, the worst case for a load in the
    well."""
    com = (TILE_MASS_G * TILE_WIDTH / 2 + load_g * load_height) / (TILE_MASS_G + load_g)
    return (TILE_HEIGHT / 2) / com


def coupon():
    import manifold3d as mf

    square = mf.CrossSection.square([COUPON_SIZE, COUPON_SIZE])
    rounded = square.offset(-COUPON_CORNER, mf.JoinType.Round).offset(
        COUPON_CORNER, mf.JoinType.Round
    )
    return rounded.extrude(COUPON_THICKNESS)


def box(size, z0, height):
    import manifold3d as mf

    x, y = size
    return mf.Manifold.cube([x, y, height]).translate([-x / 2, -y / 2, z0])


def load_cap():
    pocket = (
        TILE_HEIGHT + 2 * CAP_CLEARANCE,
        TILE_THICKNESS + 2 * CAP_CLEARANCE,
    )
    skirt = (pocket[0] + 2 * CAP_WALL, pocket[1] + 2 * CAP_WALL)
    well = (CAP_WELL_INNER[0] + 2 * CAP_WALL, CAP_WELL_INNER[1] + 2 * CAP_WALL)
    assert well[0] >= skirt[0] and well[1] >= skirt[1]
    floor_top = CAP_SKIRT_DEPTH + CAP_FLOOR
    solid = box(skirt, 0.0, CAP_SKIRT_DEPTH) + box(
        well, CAP_SKIRT_DEPTH, CAP_FLOOR + CAP_WELL_HEIGHT
    )
    return (
        solid
        - box(pocket, -1.0, CAP_SKIRT_DEPTH + 1.0)
        - box(CAP_WELL_INNER, floor_top, CAP_WELL_HEIGHT + 1.0)
    )


def to_trimesh(part):
    import numpy as np
    import trimesh

    mesh = part.to_mesh()
    return trimesh.Trimesh(
        np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts)
    )


def main():
    for name, part in (("coupon", coupon()), ("load_cap", load_cap())):
        mesh = to_trimesh(part)
        assert mesh.is_watertight, name
        path = OUT_DIR / f"friction_{name}.stl"
        mesh.export(path)
        lo, hi = mesh.bounds
        print(f"Wrote {path}: {' x '.join(f'{d:.1f}' for d in hi - lo)} mm")
    print(
        f"Unloaded, the tile slides before it tips for friction below "
        f"{TIP_TAN_UNLOADED:.2f}."
    )


if __name__ == "__main__":
    main()
