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
# dependencies = ["manifold3d==3.5.4", "numpy", "trimesh==4.11.1", "usd-core==25.11"]
# ///
"""Build the zero-pose jig: two printed stands that hold the SO follower,
torque off, at the simulator's zero pose, every joint at 0, while
scripts/real/so_follower_home.py sets the servos' homing offsets there.

The jig touches the arm only on the STS3215 servos' cases and on the fronts
of the base's two front lobes. assets/robots/so_follower/check_zero_jig.py finds
both the same on the SO-100 and on the SO-101, within 0.2 mm, so one jig
serves either, with either fixed jaw. It leaves the faces with the servos'
connectors alone: they sit on the face opposite the horn, which faces left
on the shoulder, elbow and wrist servos and right on the gripper's, and the
cables run along the arm's left side.

- Rear stand, located by the base: the back edge of its base plate rests
  against the lobes' fronts, in the bottom 8 mm, where the two bases are the
  same, and touches the base nowhere else. Pad A takes the shoulder_lift
  servo's front face: turning shoulder_pan until the face rests flat on it
  sets shoulder_pan. Pad B takes the elbow servo's bottom face, in front of
  the shoulder_lift axis: the arm leans forward onto it, which sets
  shoulder_lift.
- Front stand, placed by its stem. Pad D is the top of a STEM_RADIUS stem up
  through the hole in the fixed jaw's floor, flat against the gripper
  servo's bottom: the gripper rests on it, which sets wrist_flex, and, as
  the stem stands on both sides of the wrist_roll axis, wrist_roll. The stem
  keeps STEM_GAP off the smallest hole all round, for the print of both.
  Pad C, on the same base plate, takes the wrist_flex servo's bottom face:
  the forearm rests on it, which sets elbow_flex. Gravity closes the
  gripper, the moving jaw being on top.

Every pad but A faces up and takes the arm's weight, so the arm only presses
the stands onto the table, and the front stand needs no place beyond the
stem in the hole. Pad A is on the SO-101's face, the one nearer the
shoulder_pan axis: the SO-100's, 0.2 mm farther, pushes the rear stand
forward by that much instead of leaving a gap that shoulder_pan would close
by turning.

Each stand prints upright as it stands, without supports: the pads' faces
come out as tops or walls, and what overhangs slopes at 45 degrees or more.

Coordinates are in millimeters in the jig's frame: the origin on the
shoulder_pan axis at the table, +x forward, +z up.

Outputs, in assets/robots/so_follower/, generated and gitignored:
- zero_jig_rear.stl, zero_jig_front.stl: the stands, in the jig's frame.

Usage:
    uv run assets/robots/so_follower/fetch_so_arm.py newton_robotstudio_so101 therobotstudio_wrist_cam_vinmooog
    uv run assets/robots/so_follower/build_so_follower.py
    uv run assets/robots/so_follower/build_zero_jig.py
"""

from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "assets/robots/so_follower"
ARM_USD = OUT_DIR / "so_follower_12v_vinmooog.usda"
OUTPUTS = {name: OUT_DIR / f"zero_jig_{name}.stl" for name in ("rear", "front")}

# The servo case in its STL frame: the horn turns about z, 12.4 from the +x
# end; the face opposite the horn, -z, carries the connectors.
CASE = np.array([22.7, 12.4, 14.4])
# The rigid body each datum servo is fixed in.
SERVOS = {
    "lift": "shoulder",
    "elbow": "upper_arm",
    "wrist_flex": "lower_arm",
    "gripper": "gripper",
}
# Each pad: the servo, the face (axis, sign) it touches, and its extent on the
# face along the other two axes, in the servo's frame. The extents keep clear
# of the links, measured by check_zero_jig.py, and stay 4 mm from the
# connector side. Pad A starts 8 mm up the face, so that the 45 degree slope
# under it clears the shoulder bracket, which reaches z 102.7 in front of the
# servo.
PAD_DEPTH = 6.0
PADS = {
    "A": ("lift", 1, -1, {0: (8.0, 22.0), 2: (-13.0, 10.0)}),
    "B": ("elbow", 1, -1, {0: (5.1, 22.2), 2: (-13.0, 10.0)}),
    "C": ("wrist_flex", 1, -1, {0: (0.5, 21.6), 2: (-13.0, 10.0)}),
}
# Pad D: the stem through the fixed jaw's floor. The hole common to the
# SO-100's, the SO-101's and the camera insert's floors, the SO-101's, takes a
# circle of radius 4.49 mm around STEM_XY.
STEM_XY = (277.8, 0.7)
STEM_GAP = 1.0
STEM_RADIUS = 4.49 - STEM_GAP
# The fixed jaw comes down to z 201.
STEM_BASE = 195.0

# The base's front lobes end at LOBE_FRONT_X, the same on both bases in their
# bottom LOCATOR_HEIGHT.
LOCATOR_HEIGHT = 8.0
LOBE_FRONT_X = 25.8
# Posts are HALF_T either side of the arm's centre plane, the rear one as wide
# as its pads. Each stand stands on a PLATE thick base plate: the rear one's
# back edge, on the lobes' fronts, is the stand's only touch on the base, and
# it reaches REAR_PLATE_X forward and REAR_PLATE_Y to each side, which
# check_zero_jig.py finds keeps it from tipping; the front one runs from pad
# C to the stem, FRONT_PLATE_Y beyond each and to each side.
HALF_T = 8.0
REAR_Y = (-13.0, 10.0)
PLATE = 6.0
REAR_PLATE_X = 100.0
REAR_PLATE_Y = 40.0
FRONT_PLATE_Y = 40.0


def box(x0, x1, y0, y1, z0, z1):
    return mf.Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def owning_body(prim):
    while not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        prim = prim.GetParent()
    return prim.GetName()


def load_arm(path=ARM_USD):
    """The jig's frame as a 4 x 4 from the arm's (in mm), and each datum
    servo's STL frame in the jig's frame."""
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    servos, base_z, pan = {}, [], None
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() == "shoulder_pan":
            pan = UsdPhysics.RevoluteJoint(prim)
        if not prim.IsA(UsdGeom.Mesh) or not prim.IsActive():
            continue
        if UsdGeom.Imageable(prim).ComputePurpose() == UsdGeom.Tokens.guide:
            continue
        body = owning_body(prim)
        m = np.asarray(cache.GetLocalToWorldTransform(prim)).T
        m[:3, 3] *= 1000
        if body == "base":
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float) * 1000
            base_z.append((points @ m[:3, :3].T + m[:3, 3])[:, 2].min())
        if prim.GetName() == "sts3215_03a_v1" and body in SERVOS.values():
            servos[body] = m
    assert pan is not None, f"{path} has no shoulder_pan joint"
    body0 = stage.GetPrimAtPath(pan.GetBody0Rel().GetTargets()[0])
    origin = np.asarray(cache.GetLocalToWorldTransform(body0)).T
    origin = origin[:3, :3] @ np.asarray(pan.GetLocalPos0Attr().Get()) + origin[:3, 3]
    to_jig = np.eye(4)
    to_jig[:3, 3] = -np.array([origin[0] * 1000, origin[1] * 1000, min(base_z)])
    return to_jig, {name: to_jig @ servos[body] for name, body in SERVOS.items()}


def servo_box(frame, lo, hi):
    return box(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]).transform(
        frame[:3, :].tolist()
    )


def pad(frames, name):
    servo, axis, sign, extent = PADS[name]
    lo, hi = [0.0] * 3, [0.0] * 3
    for i, (a, b) in extent.items():
        lo[i], hi[i] = a, b
    face = sign * CASE[axis]
    lo[axis], hi[axis] = sorted((face, face + sign * PAD_DEPTH))
    return servo_box(frames[servo], lo, hi)


def bottom(part):
    return part.bounding_box()[2]


def sloped(pad_part, x0, x1, y0, y1, drop):
    """pad_part on top of a post (x0, x1) x (y0, y1), joined by a hull that
    reaches drop below the pad."""
    z = bottom(pad_part)
    return mf.Manifold.hull(
        mf.Manifold.batch_boolean(
            [pad_part, box(x0, x1, y0, y1, z - drop, z)], mf.OpType.Add
        )
    )


def rear_stand(frames):
    pad_a, pad_b = pad(frames, "A"), pad(frames, "B")
    return [
        box(LOBE_FRONT_X, REAR_PLATE_X, -REAR_PLATE_Y, REAR_PLATE_Y, 0, PLATE),
        box(55, 67, *REAR_Y, 0, bottom(pad_b)),
        sloped(pad_a, 55, 67, *REAR_Y, 55 - pad_a.bounding_box()[0]),
        sloped(pad_b, 55, 67, *REAR_Y, 6),
    ]


def front_stand(frames):
    pad_c = pad(frames, "C")
    x = (pad_c.bounding_box()[0] + pad_c.bounding_box()[3]) / 2
    sx, sy = STEM_XY
    stem = mf.Manifold.cylinder(40, STEM_RADIUS, STEM_RADIUS, 64).translate(
        [sx, sy, STEM_BASE - 1]
    )
    below_gripper = servo_box(frames["gripper"], [-CASE[0], -40, -40], [40, 40, 40])
    return [
        box(
            x - FRONT_PLATE_Y,
            sx + FRONT_PLATE_Y,
            -FRONT_PLATE_Y,
            FRONT_PLATE_Y,
            0,
            PLATE,
        ),
        box(x - 8, x + 8, -HALF_T, HALF_T, 0, bottom(pad_c)),
        sloped(pad_c, x - 8, x + 8, -HALF_T, HALF_T, 6),
        box(sx - 6, sx + 6, sy - 6, sy + 6, 0, STEM_BASE),
        stem - below_gripper,
    ]


def to_trimesh(parts):
    m = mf.Manifold.batch_boolean(parts, mf.OpType.Add).to_mesh()
    return trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts)


def build(path=ARM_USD):
    _, frames = load_arm(path)
    return {
        "rear": to_trimesh(rear_stand(frames)),
        "front": to_trimesh(front_stand(frames)),
    }


def main():
    for name, mesh in build().items():
        assert mesh.is_watertight, name
        mesh.export(OUTPUTS[name])
        size = mesh.bounds[1] - mesh.bounds[0]
        print(
            f"{OUTPUTS[name].relative_to(ROOT)}: {mesh.volume / 1000:.0f} cm3, "
            f"{size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm"
        )


if __name__ == "__main__":
    main()
