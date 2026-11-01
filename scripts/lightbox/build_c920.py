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
# dependencies = ["manifold3d==3.5.4", "networkx", "numpy", "scipy", "trimesh==4.11.1", "usd-core==25.11"]
# ///
"""Draw a Logitech C920 webcam as USD, for v1's front_cam.

Logitech gives the camera as 94 mm wide, 29 mm high and 24 mm deep; the rest
is read off Logitech's front product photo, scaled to that width (about
0.097 mm per pixel), and is approximate:

- the body: flat at the front with small rounded edges, well rounded at the
  back, its outer ends rounded in front view;
- two 18 mm end blocks, matte, where the real camera has a dotted grille,
  each with a 1.3 mm blue stripe on its inner edge;
- a glossy middle section with a 51 x 22 mm front panel;
- the lens: a 19 mm ring, a 14 mm step and an 8 mm barrel around the glass,
  in the middle of the front;
- the clip, folded under the body as it is on a tripod: 47 mm wide, 9 mm
  thick, reaching 14 mm behind the body. The tripod thread is in the middle
  of its underside; customData["webcam"]["tripod_mount_m"] gives it.

No lettering, grille holes, cable or privacy shutter.

The frame is the camera's, as USD cameras have it: origin at the front of the
lens, looking down -z, +y up in the image; the body is at +z. It is a visual
prop with no collider: v1's front_cam reads only its tripod thread and
bounds, to place the real camera (scripts/mahjong/scene/front_camera.py).

Usage:
    uv run scripts/lightbox/build_c920.py
"""

import sys
from pathlib import Path

import manifold3d as mf

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "assets/robots/so_follower")
)
from build_so_follower import (
    SEGMENTS,
    define_material,
    define_mesh,
    new_stage,
    save,
    watertight,
)
from pxr import Gf, UsdShade

OUT_DIR = Path(__file__).resolve().parents[2] / "assets/objects/c920"

# Millimeters.
WIDTH, HEIGHT, DEPTH = 94.0, 29.0, 24.0  # Logitech's; depth with the lens
FRONT = 1.5  # the lens barrel stands this far out of the front panel
FRONT_RADIUS, BACK_RADIUS = 2.0, 8.0  # side profile, front and back edges
END_RADIUS = 4.0  # outer corners in front view
MIDDLE = 55.0  # glossy middle section, between the end blocks
STRIPE = 1.3  # blue stripe on each end block's inner edge
PANEL = (51.0, 22.0, 0.3)  # front panel: width, height, how far it stands out
RING, STEP, BARREL, GLASS = 19.0, 14.0, 8.0, 5.0  # lens diameters
CLIP = (47.0, 9.0, 14.0)  # folded clip: width, thickness, reach behind the body
CLIP_FRONT = 4.0  # where the clip starts behind the lens front
TRIPOD_MOUNT = (0.0, -HEIGHT / 2 - CLIP[1], (CLIP_FRONT + DEPTH + CLIP[2]) / 2)

LOOKS = {  # name: (sRGB, roughness)
    "Middle": ((0.04, 0.04, 0.04), 0.15),
    "Panel": ((0.025, 0.025, 0.03), 0.1),
    "Ends": ((0.035, 0.035, 0.035), 0.75),
    "Stripes": ((0.18, 0.28, 0.75), 0.3),
    "Ring": ((0.08, 0.08, 0.085), 0.25),
    "Barrel": ((0.02, 0.02, 0.02), 0.2),
    "Glass": ((0.01, 0.012, 0.02), 0.05),
    "Clip": ((0.04, 0.04, 0.04), 0.6),
}
SPECIFICATIONS = "https://support.logi.com/hc/en-us/articles/360023307294-C920-Technical-Specifications"
PHOTO = (
    "https://resource.logitech.com/content/dam/logitech/en/products/webcams/"
    "c920s/gallery/c920s-gallery-3.png"
)


def rounded(width, height, radius):
    core = mf.CrossSection.square((width - 2 * radius, height - 2 * radius), True)
    return core.offset(radius, mf.JoinType.Round, circular_segments=SEGMENTS)


def box(lo, hi):
    return mf.Manifold.cube([b - a for a, b in zip(lo, hi, strict=True)]).translate(lo)


def disk(diameter, z0, z1, hole=0.0):
    solid = mf.Manifold.cylinder(z1 - z0, diameter / 2, circular_segments=SEGMENTS)
    if hole:
        solid -= mf.Manifold.cylinder(
            z1 - z0 + 0.2, hole / 2, circular_segments=SEGMENTS
        ).translate((0, 0, -0.1))
    return solid.translate((0, 0, z0))


def body():
    """The body's side profile extruded across, cut by its front outline."""
    front, back, half = FRONT, DEPTH, HEIGHT / 2
    corners = [
        (front + FRONT_RADIUS, half - FRONT_RADIUS, FRONT_RADIUS),
        (front + FRONT_RADIUS, -half + FRONT_RADIUS, FRONT_RADIUS),
        (back - BACK_RADIUS, half - BACK_RADIUS, BACK_RADIUS),
        (back - BACK_RADIUS, -half + BACK_RADIUS, BACK_RADIUS),
    ]
    profile = mf.CrossSection.hull(
        sum(
            (
                mf.CrossSection.circle(r, circular_segments=SEGMENTS).translate((z, y))
                for z, y, r in corners
            ),
            mf.CrossSection(),
        )
    )
    # Drawn with the section's x as depth (z) and y as height, and extruded
    # along x, by an exact matrix.
    across = mf.Manifold.extrude(profile, WIDTH).transform(
        [[0, 0, 1, -WIDTH / 2], [0, 1, 0, 0], [1, 0, 0, 0]]
    )
    outline = mf.Manifold.extrude(rounded(WIDTH, HEIGHT, END_RADIUS), DEPTH + 2)
    return across ^ outline.translate((0, 0, -1))


def parts():
    solid = body()
    reach = WIDTH / 2 + 1
    middle = box((-MIDDLE / 2, -HEIGHT, -1), (MIDDLE / 2, HEIGHT, DEPTH + 1))
    inner = MIDDLE / 2 + STRIPE
    stripes = box((-inner, -HEIGHT, -1), (inner, HEIGHT, DEPTH + 1)) - middle
    ends = box((-reach, -HEIGHT, -1), (reach, HEIGHT, DEPTH + 1)) - middle - stripes
    width, height, proud = PANEL
    panel = mf.Manifold.extrude(rounded(width, height, 2.0), proud).translate(
        (0, 0, FRONT - proud)
    )
    lens_cut = mf.Manifold.cylinder(FRONT + 1, RING / 2, circular_segments=SEGMENTS)
    clip_width, clip_thick, clip_reach = CLIP
    clip = mf.Manifold.extrude(
        rounded(clip_width, DEPTH + clip_reach - CLIP_FRONT, 3.0), clip_thick
    ).transform(
        [
            [1, 0, 0, 0],
            [0, 0, 1, -HEIGHT / 2 - clip_thick],
            [0, 1, 0, (CLIP_FRONT + DEPTH + clip_reach) / 2],
        ]
    )
    return {
        "Middle": watertight(solid ^ middle),
        "Stripes": watertight(solid ^ stripes),
        "Ends": watertight(solid ^ ends),
        "Panel": watertight(panel - lens_cut),
        "Ring": watertight(disk(RING, 1.0, FRONT, hole=STEP) + disk(STEP, 0.6, 1.05)),
        "Barrel": watertight(disk(BARREL, 0.0, 0.6, hole=GLASS)),
        "Glass": watertight(disk(GLASS, 0.4, 0.5)),
        "Clip": watertight(clip),
    }


def main():
    stage = new_stage(OUT_DIR / "c920.usda", "C920")
    for name, tri in parts().items():
        srgb, roughness = LOOKS[name]
        look = define_material(stage, f"/C920/Looks/{name}", srgb, roughness)
        mesh = define_mesh(stage, f"/C920/{name}", tri)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(look)
    stage.GetDefaultPrim().SetCustomDataByKey(
        "webcam",
        {
            "product": "Logitech C920 HD Pro Webcam",
            "body_mm": Gf.Vec3d(WIDTH, HEIGHT, DEPTH),
            "tripod_mount_m": Gf.Vec3d(*(v / 1000 for v in TRIPOD_MOUNT)),
            "frame": "USD camera frame: origin at the lens front, looking down -z, +y up",
            "source": f"dimensions from {SPECIFICATIONS}, proportions from "
            f"{PHOTO}, read 2026-09-30; the model is drawn here",
        },
    )
    save(stage)


if __name__ == "__main__":
    main()
