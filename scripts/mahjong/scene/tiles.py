"""v1's tile USDs: one per face, wrapping the shared mahjong set's.

Each wrapper references assets/objects/mahjong/tiles/<face>.usda and changes
two things about its collider: a box in place of the rounded convex hull,
which sank through boxes under Newton's MuJoCo solver and is within the real
tile's 1 mm corner radius; and no physics material, since the set's friction
is provisional, so the simulator's default applies.
"""

import json
from pathlib import Path

from pxr import Sdf, UsdPhysics

from .usd import ROOT, new_stage, reference_path, save

SET_DIR = ROOT / "assets/objects/mahjong"


def tile_size() -> tuple[float, float, float]:
    """Width (x), height (y) and thickness (z) of a tile, in meters; the face
    is its +z side, the glyph's top toward +y."""
    mm = json.loads((SET_DIR / "metadata.json").read_text())["dimensions_mm_xyz"]
    return tuple(v / 1000 for v in mm)


def write_tile(path: Path, face_id: str) -> None:
    stage = new_stage(path, "Mahjong")
    stage.GetDefaultPrim().GetReferences().AddReference(
        reference_path(SET_DIR / "tiles" / f"{face_id}.usda", path)
    )
    collision = stage.OverridePrim("/Mahjong/Collision")
    collision.CreateAttribute(
        "physics:approximation", Sdf.ValueTypeNames.Token, custom=False
    ).Set(UsdPhysics.Tokens.boundingCube)
    collision.CreateRelationship("material:binding:physics", custom=False).SetTargets(
        []
    )
    save(stage)
