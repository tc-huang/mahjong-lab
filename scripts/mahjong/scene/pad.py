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

"""The A4 black foam pad the tiles lie on."""

from pxr import Gf, UsdGeom

from .usd import add_box, add_hidden_collider, define_material

# The real pad: A4 landscape, the long side along y, facing the arm; 2 mm.
SIZE = (0.210, 0.297, 0.002)
# Black foam: color and roughness are estimates, not measured.
FOAM_SRGB = (0.08, 0.08, 0.08)
FOAM_ROUGHNESS = 0.95
# The pad's center, straight out from the shoulder_pan axis: v0's 0.2324 m
# rounded toward the arm, which has to reach the far corners. v0's trays
# still fit between the arm and the pad, with 2.6 mm to spare.
CENTER_FROM_PAN_AXIS = 0.23
# Under MuJoCo-Warp a tile set down on the 2 mm pad sank through it and the
# box floor, so a thicker hidden box backs the pad's top.
BACKING_DEPTH = 0.05


def pad_center(pan_axis_xy: tuple[float, float], table_top: float) -> Gf.Vec3d:
    """The center of the pad's underside."""
    return Gf.Vec3d(pan_axis_xy[0] + CENTER_FROM_PAN_AXIS, pan_axis_xy[1], table_top)


def add_pad(stage, path, center: Gf.Vec3d) -> None:
    """The pad with its underside centered at center, and its backing."""
    pad = UsdGeom.Xform.Define(stage, path)
    pad.AddTranslateOp().Set(center)
    foam = define_material(stage, f"{path}/Looks/Foam", FOAM_SRGB, FOAM_ROUGHNESS)
    sx, sy, sz = SIZE
    add_box(
        stage,
        f"{path}/Foam",
        (-sx / 2, -sy / 2, 0.0),
        (sx / 2, sy / 2, sz),
        foam,
        collide=True,
    )
    add_hidden_collider(
        stage,
        f"{path}/Backing",
        (0.0, 0.0, sz - BACKING_DEPTH / 2),
        (sx, sy, BACKING_DEPTH),
    )
