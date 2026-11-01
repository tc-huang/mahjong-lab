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
"""Build the SO follower as set up here, on newton-assets' SO-101: 12 V servo
parameters, and a Vinmooog webcam on The Robot Studio's wrist mount for it
instead of Menagerie's camera mount.

- The mount is Optional/Wrist_Cam_Mount_Vinmooog_Webcam/stl/Webcam_Mount_Wrist.stl
  from TheRobotStudio/SO-ARM100, fetched by fetch_so_arm.py. Its tab is bolted
  with one M3 x 12 into the nut pocket on the fixed jaw's outer face, the one
  nearer the moving jaw; the cradle hangs off that face, toward the wrist, and
  holds the webcam face down, its lens through the cradle's floor.
- The fixed jaw is the SO-100's Updated_Wrist_Camera_Insert.stl, from the same
  directory, as on the owner's arm, in place of the SO-101's; the mount bolts
  into its one nut pocket. The SO-101 jaw's colliders stay: the two parts
  differ only below the fingers.
- The webcam is drawn here from the product drawing's 70 x 26 x 23 mm: its
  clip stand is taken off, and it goes into the cradle upside down relative
  to the upstream photos, so the jaws show at the bottom of its image.
- so101.usda from newton-assets is referenced, not copied. The camera_mount
  body keeps its fixed joint to the gripper; its Menagerie mesh and colliders
  are deactivated, and the mount, the webcam, their box colliders and their
  mass take their place.
- Every link's mass, center of mass and inertia are computed from the meshes
  drawn on it, in place of so101.usda's estimates: the printed parts at the
  owner's 50% infill of PLA Basic, each STS3215 as 55 g.
- The printed parts are the owner's Bambu PLA Basic Gold; the STS3215 servos
  keep so101.usda's black.
- The jaws' friction is JAW_FRICTION, from published PLA coefficients, in
  place of so101.usda's unsourced 1.0.
- The "simulator" variant set picks what the simulator drives the arm with.
  "newton", the default, keeps so101.usda's MjcActuators and its fixed joint
  to the world, for Newton loading the arm as it is. "isaaclab" deactivates
  both: Isaac Lab drives the joints with its own PD actuators, and places the
  arm per environment and fixes the root itself (fix_root_link).

Outputs, in assets/robots/so_follower/:
- so_follower_12v_vinmooog.usda: the arm; reference it where so101.usda was.
- vinmooog_webcam.usda: the webcam, drawn here. Its frame is the camera's, as USD
  cameras have it: origin at the front of the lens, looking down -z, +y up in
  the image.
- webcam_mount_wrist.usdc, wrist_camera_insert.usdc: the upstream mount and
  fixed jaw converted to meters, in their STL frames. Generated and
  gitignored, like the rest of assets/robots/so_follower/upstream/.

Usage:
    uv run assets/robots/so_follower/fetch_so_arm.py newton_robotstudio_so101 therobotstudio_wrist_cam_vinmooog
    uv run assets/robots/so_follower/build_so_follower.py
"""

import math
import os
import sys
from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/lightbox"))
from build_trays import (
    PLA_BLACK_ROUGHNESS,
    PLA_BLACK_SRGB,
    PLA_DENSITY,
    PLA_FRICTION,
    PLA_FRICTION_COMBINE,
    srgb_to_linear,
)
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "assets/robots/so_follower"
UPSTREAM = OUT_DIR / "upstream"
SO101 = UPSTREAM / "newton_robotstudio_so101/usd_structured/so101.usda"
MOUNT_STL = UPSTREAM / "therobotstudio_wrist_cam_vinmooog/stl/Webcam_Mount_Wrist.stl"
INSERT_STL = MOUNT_STL.with_name("Updated_Wrist_Camera_Insert.stl")
GRIPPER = "/so101/Geometry/base/shoulder/upper_arm/lower_arm/wrist/gripper"
CAMERA_MOUNT = f"{GRIPPER}/camera_mount"
FOLLOWER = f"{GRIPPER}/wrist_roll_follower_so101_v1"
INSERT = f"{GRIPPER}/wrist_camera_insert"
OPTICS = f"{CAMERA_MOUNT}/webcam/optics"

# Millimeters from here on, except in the USD writers.
# The mount's tab, measured on the STL: its flat face against the fixed jaw
# has outward normal (0, 3, -2) / sqrt(13) and lies 42.989 along it; along
# TAB_ALONG, which runs up the tab toward the cradle, the tab spans 30 to 47
# and the M3 hole is at 41, and across it x spans -18.805 to 3.195.
TAB_NORMAL = np.array([0.0, 3.0, -2.0]) / math.sqrt(13.0)
TAB_ALONG = np.array([0.0, 2.0, 3.0]) / math.sqrt(13.0)
TAB_FACE = 42.989
TAB_BACK = 34.989  # the bolt-head side; the tab is 8 mm thick
TAB_ALONG_RANGE = (30.0, 47.0)
TAB_X_RANGE = (-18.805, 3.195)
TAB_HOLE = np.array([-7.805, 0.0, 0.0]) + 41.0 * TAB_ALONG + TAB_FACE * TAB_NORMAL
# The fixed jaw, Updated_Wrist_Camera_Insert.stl: its outer face at y = -24.00
# has one M3 nut pocket, at x = -5.0, z = 23.40. Its STL shares the SO-101
# jaw's (wrist_roll_follower_so101_v1) frame, whose face is at y = -24.22 with
# pockets at x = -5.0 and 3.1, z = 24.35.
FOLLOWER_NUT = np.array([-5.0, -24.00, 23.40])
# The tab turns about its one bolt by this much from the upstream photos'
# angle, about the jaw's +y: fitted on 2026-10-03 to the fixed jaw's outline
# in the owner's gripper_cam, as compare_camera.py overlays it.
MOUNT_TURN_DEG = -3.5
# The webcam's optics look this much off its body, about the image's x through
# the lens: fitted the same way, after the bolt was tightened, which kept
# MOUNT_TURN_DEG. Tilting the body instead would cut it into the cradle.
OPTICS_TILT_DEG = -2.25
# The cradle, measured on the STL: a floor from z = 31.2 to 35 with a 20 mm
# hole for the lens centered at (-7.805, 19.5), in line with the tab's hole,
# walls whose inner faces taper from 27 mm apart at the floor to 25.4 at the
# webcam's back, and two M3 x 35 bolts along y at z = 56.5 that hold that
# back down; everything with z above 29 and y below 40.
CRADLE_LENS = np.array([-7.805, 19.5, 35.0])
CRADLE = (np.array([-28.0, -0.1, 29.0]), np.array([12.4, 40.0, 61.6]))

# Vinmooog 1080p webcam (Amazon ASIN B0BG1YJWFN), from the listing's drawing:
# a 70 x 26 mm stadium, 23 mm deep with the lens. The lens bezel's 19 mm and
# 3 mm and the body's 20 mm are estimates; the 18 g was weighed without the
# clip stand.
WEBCAM_BODY = (70.0, 26.0, 20.0)
WEBCAM_BEZEL = (19.0, 3.0)  # diameter, protrusion from the front face
WEBCAM_GLASS = 11.0
WEBCAM_EDGE = 1.5  # rounding of the body's front and back edges
WEBCAM_MASS = 0.018  # kg

# The owner prints the arm's parts, the wrist mount among them, at 50% infill,
# and takes each STS3215 as 55 g. Taken as the fraction of PLA_DENSITY a print
# weighs, 50% leaves out the solid walls and skins, so it is a lower bound.
# Why these replace so101.usda's masses, and what they leave out:
# assets/robots/so_follower/README.md, "Masses".
PRINT_INFILL = 0.5
SERVO_MASS = 0.055  # kg
# The listing gives f = 3.6 mm. The aperture gives the real webcam's
# horizontal field of view at 640 x 480, 41.25 degrees, calibrated with
# scripts/real/calibrate_camera.py (fx 850.3 px); its distortion and
# off-centre principal point are not modelled.
WEBCAM_CAMERA = {
    "source": "Vinmooog webcam, f from the listing, aperture from a calibration",
    "focal_length": 3.6,
    "horizontal_aperture": 2.71,
}

# The STS3215 12 V servos as LeRobot's so_follower drives them (firmware P 16):
# Rhoban/bam's m1 model identified on the 12 V servo, mapped onto a MuJoCo
# position actuator below. so101.usda carries Menagerie's kp 998.22, kv 2.731
# and forcerange 2.94 instead, which come from datasheet values and an assumed
# 1 ohm winding. Why these, and what they leave out:
# assets/robots/so_follower/README.md, "Servos".
#
# bam/params/feetech_sts3215_12V/m1.json, Rhoban/bam pull request 20 at ca3b3a3.
BAM_M1 = {
    "kt": 2.2261708626710552,
    "R": 4.061801280762969,
    "error_gain_ratio": 1.0438063094224284,
    "armature": 0.027981751468093476,
    "friction_base": 0.19999999999986195,
    "friction_viscous": 0.03853392354141533,
    "max_velocity": 4.939844309274142,
    "command_delay": 0.004074305535195527,
}
# STS3215Actuator in bam/feetech/actuator.py at the same commit: the duty cycle
# per radian of error and unit of firmware P, and the largest duty cycle.
BAM_ERROR_GAIN = 0.166
BAM_MAX_PWM = 0.97
FIRMWARE_P = 16
SUPPLY_V = 12.0
# m1's firmware is duty = clip(error_gain * ratio * P * error, +-max_pwm) and
# its motor kt * (V * duty - kt * qd) / R; a MuJoCo position actuator with this
# kp and forcerange, plus the back-EMF kt^2 / R in the joint damping, is the
# same law. bam.to_mujoco at ca3b3a3 differs from it in two places: it
# multiplies kp by max_pwm and leaves out error_gain_ratio (kp 16.94), and
# leaves max_pwm out of forcerange (6.58). The firmware's rate limit on its
# internal target and the command delay have no MuJoCo counterpart; they are
# recorded for a simulator to apply, as v0's Newton scene did. v1's Isaac Lab
# drives apply neither (src/mahjong_lab/assets/so101.py).
# Units: N m/rad, N m s/rad, kg m^2, N m, rad/s, s.
_STALL_TORQUE = SUPPLY_V * BAM_M1["kt"] / BAM_M1["R"]
SERVO = {
    "kp": round(
        BAM_ERROR_GAIN * BAM_M1["error_gain_ratio"] * FIRMWARE_P * _STALL_TORQUE, 4
    ),
    "damping": round(BAM_M1["friction_viscous"] + BAM_M1["kt"] ** 2 / BAM_M1["R"], 4),
    "armature": round(BAM_M1["armature"], 4),
    "frictionloss": round(BAM_M1["friction_base"], 4),
    "forcerange": round(BAM_MAX_PWM * _STALL_TORQUE, 4),
    "max_velocity": round(BAM_M1["max_velocity"], 4),
    "command_delay": round(BAM_M1["command_delay"], 4),
}
# LeRobot writes Max_Torque_Limit 500 (of 1000) to the gripper servo only.
GRIPPER_TORQUE_FRACTION = 0.5
# The arm joints' range, +- degrees about the zero pose, the same on the real
# arm, where scripts/real/so_follower_home.py writes them as the
# servos' position limits: round numbers at least 3.5 degrees inside the
# SO-100's and the SO-101's hard stops as their meshes put them, except
# elbow_flex, which reaches the owner's rest pose at 90 degrees, short of
# where this arm's forearm meets its upper arm. The gripper keeps
# so101.usda's -10 to 100. Why each: assets/robots/so_follower/README.md,
# "Joint ranges".
JOINT_LIMITS_DEG = {
    "shoulder_pan": 100.0,
    "shoulder_lift": 100.0,
    "elbow_flex": 90.0,
    "wrist_flex": 95.0,
    "wrist_roll": 150.0,
}
# The jaws' printed PLA against a tile, in place of so101.usda's 1.0, which
# has no stated source: build_trays' PLA_FRICTION, the trays' and the rack's
# too, until the jaws are measured. Newton and MuJoCo use the dynamic one
# only; PLA_FRICTION_COMBINE makes PhysX, which averages two materials by
# default, take the jaw's as MuJoCo's geom priority does. Why, and when to
# measure instead: assets/robots/so_follower/README.md, "Jaw friction".
JAW_FRICTION = dict(PLA_FRICTION)
# The physics material the jaws' colliders, and the wrist mount's, bind.
JAW_MATERIAL = "/so101/Physics/PhysicsMaterial_1"

# Where every input came from; written into the USD files' customData. See
# assets/robots/so_follower/README.md for reliability and what was taken.
SOURCES = {
    "arm": "newton-physics/newton-assets robotstudio_so101/usd_structured/"
    "so101.usda at a0547548eaa966c2f5478bee496c3cfba1fa98fc, Apache-2.0; "
    "referenced, not copied",
    "mount": "TheRobotStudio/SO-ARM100 Optional/Wrist_Cam_Mount_Vinmooog_Webcam/"
    "stl/Webcam_Mount_Wrist.stl at 5f6d2b876a53a4872e405b991dd925556c9e38a4, "
    "Apache-2.0",
    "mount_fitting": "the same directory's README.md and "
    "stl/Updated_Wrist_Camera_Insert.stl, and media/cam_mount1.jpg and "
    "cam_mount2.jpg at the same commit; the angle about the bolt fitted to "
    "the owner's gripper_cam on 2026-10-03",
    "fixed_jaw": "TheRobotStudio/SO-ARM100 Optional/Wrist_Cam_Mount_Vinmooog_Webcam/"
    "stl/Updated_Wrist_Camera_Insert.stl at 5f6d2b876a53a4872e405b991dd925556c9e38a4, "
    "Apache-2.0; drawn only, the SO-101 jaw's colliders kept",
    "webcam": "Amazon listing ASIN B0BG1YJWFN (Vinmooog), product drawing and "
    "specifications, read 2026-09-30; the model is drawn here",
    "servo": "Rhoban/bam pull request 20 at ca3b3a3, "
    "bam/params/feetech_sts3215_12V/m1.json, Apache-2.0, not merged; that "
    "commit's STS3215Actuator control law at firmware P 16 and 12 V, mapped onto "
    "a MuJoCo position actuator. Gripper torque "
    "from LeRobot 0.6.1 lerobot/robots/so_follower/so_follower.py",
    "jaw_friction": "Stoimenov et al., Static and Kinetic Friction of 3D Printed "
    "Polymers and Composites, Tribology in Industry 46(1) 97-106, 2024, "
    "doi:10.24874/ti.1546.08.23.10: PLA on ground steel, dry, 30 to 70 N; "
    "the middle of its ranges, not measured on a tile",
}

GOLD_SRGB_HEX = "#E4BD68"  # Bambu Lab PLA Basic Gold (10401)
# The mount is printed in Bambu Lab PLA Basic Black (10101), like the trays
# and the rack.
MOUNT_MATERIAL = "Bambu Lab PLA Basic Black (10101); sRGB #262626 is an estimate"
BODY_SRGB = (0.06, 0.06, 0.06)
BEZEL_SRGB = (0.03, 0.03, 0.03)
GLASS_SRGB = (0.01, 0.012, 0.02)
SEGMENTS = 96


def transform(rotation, translation):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rotation, translation
    return m


def to_gf(m, scale=1.0):
    """A column-vector transform in millimeters as a USD matrix in meters."""
    m = m.copy()
    m[:3, 3] *= scale
    return Gf.Matrix4d(*m.T.flatten().tolist())


def x_turn(degrees):
    """A rotation about x as a 4 x 4 transform."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return transform(
        np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]), np.zeros(3)
    )


def gf_quat(rotation):
    return Gf.Quatf(
        Gf.Matrix4d(*transform(rotation, np.zeros(3)).T.flatten().tolist())
        .ExtractRotationQuat()
        .GetNormalized()
    )


def frames(arm):
    """(mount STL frame to gripper, webcam frame to gripper), in millimeters.

    The tab's face goes flat on the fixed jaw's outer face with the holes
    lined up, and the tab runs from the hole toward the wrist, so the cradle
    hangs below the jaw's servo and the lens looks toward the jaw tips; then
    it turns MOUNT_TURN_DEG about the bolt.
    """
    # Columns: the fixed jaw STL's images of the mount's x, tab normal and
    # tab direction. The face normals oppose; the fixed jaw's face is -y.
    mount_axes = np.column_stack([(1.0, 0.0, 0.0), TAB_NORMAL, TAB_ALONG])
    follower_axes = np.column_stack([(-1.0, 0.0, 0.0), (0, 1.0, 0), (0, 0, -1.0)])
    rotation = follower_axes @ mount_axes.T
    mount_to_follower = transform(rotation, FOLLOWER_NUT - rotation @ TAB_HOLE)
    c, s = (
        math.cos(math.radians(MOUNT_TURN_DEG)),
        math.sin(math.radians(MOUNT_TURN_DEG)),
    )
    turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    mount_to_follower = (
        transform(turn, FOLLOWER_NUT - turn @ FOLLOWER_NUT) @ mount_to_follower
    )
    local = UsdGeom.Xformable(arm.GetPrimAtPath(FOLLOWER)).GetLocalTransformation()
    follower_to_gripper = np.array(local).T
    follower_to_gripper[:3, 3] *= 1000.0
    mount_to_gripper = follower_to_gripper @ mount_to_follower
    # Upside down: the webcam's image up is the mount's -y, away from the
    # jaw, and its x the mount's -x; it looks out through the floor, -z.
    lens = CRADLE_LENS - (0.0, 0.0, WEBCAM_BEZEL[1])
    webcam_to_mount = transform(np.diag([-1.0, -1.0, 1.0]), lens)
    return mount_to_gripper, mount_to_gripper @ webcam_to_mount


def load_mount():
    if not MOUNT_STL.exists():
        raise SystemExit(
            f"{MOUNT_STL} is missing; run "
            "uv run assets/robots/so_follower/fetch_so_arm.py therobotstudio_wrist_cam_vinmooog"
        )
    tri = trimesh.load(MOUNT_STL)
    tri.merge_vertices()
    return tri


def load_insert():
    if not INSERT_STL.exists():
        raise SystemExit(
            f"{INSERT_STL} is missing; run "
            "uv run assets/robots/so_follower/fetch_so_arm.py therobotstudio_wrist_cam_vinmooog"
        )
    tri = trimesh.load(INSERT_STL)
    tri.merge_vertices()
    return tri


def stadium(length, height, inset=0.0):
    end = mf.CrossSection.circle(height / 2 - inset, circular_segments=SEGMENTS)
    offset = (length - height) / 2
    return mf.CrossSection.hull(
        end.translate((-offset, 0)) + end.translate((offset, 0))
    )


def watertight(solid):
    """A manifold as a trimesh, checked closed."""
    m = solid.to_mesh()
    tri = trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts, process=True)
    assert tri.is_watertight
    return tri


def webcam_parts():
    """Body, bezel and glass as trimeshes in the webcam frame, millimeters."""
    length, height, depth = WEBCAM_BODY
    bezel_d, bezel_h = WEBCAM_BEZEL
    z0, z1 = bezel_h, bezel_h + depth
    slabs = [
        (stadium(length, height, WEBCAM_EDGE), z0, z0 + 0.01),
        (stadium(length, height), z0 + WEBCAM_EDGE, z1 - WEBCAM_EDGE),
        (stadium(length, height, WEBCAM_EDGE), z1 - 0.01, z1),
    ]
    body = mf.Manifold.hull(
        sum(
            (mf.Manifold.extrude(s, b - a).translate((0, 0, a)) for s, a, b in slabs),
            mf.Manifold(),
        )
    )
    ring = mf.Manifold.cylinder(
        bezel_h + 0.5, bezel_d / 2, circular_segments=SEGMENTS
    ) - mf.Manifold.cylinder(
        1.0, WEBCAM_GLASS / 2, circular_segments=SEGMENTS
    ).translate((0, 0, -0.5))
    glass = mf.Manifold.cylinder(0.2, WEBCAM_GLASS / 2, circular_segments=SEGMENTS)
    glass = glass.translate((0, 0, 0.5))
    return {
        "Body": watertight(body),
        "Bezel": watertight(ring),
        "Glass": watertight(glass),
    }


def define_mesh(stage, path, tri, scale=0.001, smooth_angle=30.0):
    smooth = trimesh.graph.smooth_shade(tri, angle=math.radians(smooth_angle))
    mesh = UsdGeom.Mesh.Define(stage, path)
    points = Vt.Vec3fArray.FromNumpy((smooth.vertices * scale).astype(np.float32))
    mesh.CreatePointsAttr(points)
    mesh.CreateNormalsAttr(
        Vt.Vec3fArray.FromNumpy(smooth.vertex_normals.astype(np.float32))
    )
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateFaceVertexCountsAttr([3] * len(smooth.faces))
    mesh.CreateFaceVertexIndicesAttr(smooth.faces.flatten().tolist())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(UsdGeom.Mesh.ComputeExtent(points))
    return mesh


def define_material(stage, path, srgb, roughness):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*(srgb_to_linear(c) for c in srgb))
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def new_stage(path, default_prim):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetMetadata("kilogramsPerUnit", 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{default_prim}")
    stage.SetDefaultPrim(root.GetPrim())
    return stage


def save(stage):
    layer = stage.GetRootLayer()
    if layer.GetFileFormat().formatId == "usda":
        # Match the end-of-file-fixer hook: exactly one trailing newline.
        Path(layer.realPath).write_text(layer.ExportToString().rstrip() + "\n")
    else:
        layer.Save()
    print(f"Wrote {layer.realPath}")


def write_webcam(parts):
    stage = new_stage(OUT_DIR / "vinmooog_webcam.usda", "Webcam")
    looks = {
        "Body": define_material(stage, "/Webcam/Looks/Body", BODY_SRGB, 0.45),
        "Bezel": define_material(stage, "/Webcam/Looks/Bezel", BEZEL_SRGB, 0.25),
        "Glass": define_material(stage, "/Webcam/Looks/Glass", GLASS_SRGB, 0.05),
    }
    for name, tri in parts.items():
        mesh = define_mesh(stage, f"/Webcam/{name}", tri)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(looks[name])
    stage.GetDefaultPrim().SetCustomDataByKey(
        "webcam",
        {
            "product": "Vinmooog 1080p webcam, Amazon ASIN B0BG1YJWFN",
            "body_mm": Gf.Vec3d(*WEBCAM_BODY),
            "frame": "USD camera frame: origin at the lens front, looking down -z, +y up",
            "source": SOURCES["webcam"],
        },
    )
    save(stage)


def write_mount(tri):
    stage = new_stage(OUT_DIR / "webcam_mount_wrist.usdc", "WebcamMountWrist")
    stage.GetDefaultPrim().SetCustomDataByKey(
        "source",
        "TheRobotStudio/SO-ARM100 Optional/Wrist_Cam_Mount_Vinmooog_Webcam/stl/"
        "Webcam_Mount_Wrist.stl at 5f6d2b8, Apache-2.0; scaled to meters",
    )
    define_mesh(stage, "/WebcamMountWrist/Mesh", tri)
    save(stage)


def write_insert(tri):
    stage = new_stage(OUT_DIR / "wrist_camera_insert.usdc", "WristCameraInsert")
    stage.GetDefaultPrim().SetCustomDataByKey("source", SOURCES["fixed_jaw"])
    define_mesh(stage, "/WristCameraInsert/Mesh", tri)
    save(stage)


def solid_part(tri, density=None, mass=None):
    """(mass, center of mass, inertia about it) of a closed mesh in
    millimeters, filled at a density in kg/m^3 or to a mass in kg; SI units."""
    solid = tri.copy()
    trimesh.repair.fill_holes(solid)
    if solid.volume < 0:
        solid.invert()
    if density is None:
        density = mass / (solid.volume * 1e-9)
    return (
        solid.volume * 1e-9 * density,
        solid.center_mass * 1e-3,
        solid.moment_inertia * 1e-15 * density,
    )


def mass_properties(mount, webcam_box):
    """Mass, center of mass, diagonal inertia and principal axes of the mount
    and the webcam together, in the gripper frame, SI units.

    mount: the printed mount as a trimesh in the gripper frame, millimeters.
    webcam_box: (center, axes, half extents) in the gripper frame.
    """
    parts = [solid_part(mount, density=PLA_DENSITY * PRINT_INFILL)]
    center, axes, half = webcam_box
    a, b, c = 2e-3 * np.asarray(half)
    box_inertia = (
        WEBCAM_MASS / 12 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])
    )
    parts.append((WEBCAM_MASS, center * 1e-3, axes @ box_inertia @ axes.T))
    mass, com, values, vectors = combine(parts)
    return mass, parts[0][0], com, values, vectors


def combine(parts):
    """Mass, center of mass, diagonal inertia and principal axes of rigidly
    joined (mass, center of mass, inertia about it) parts."""
    mass = sum(m for m, _, _ in parts)
    com = sum(m * p for m, p, _ in parts) / mass
    inertia = np.zeros((3, 3))
    for m, p, i in parts:
        d = p - com
        inertia += i + m * (d @ d * np.eye(3) - np.outer(d, d))
    values, vectors = np.linalg.eigh(inertia)
    if np.linalg.det(vectors) < 0:
        vectors[:, 2] *= -1
    return mass, com, values, vectors


def link_parts(stage, body):
    """(name, mass, center of mass, inertia about it) of each mesh drawn on
    one link, in its frame, SI units: printed parts at PRINT_INFILL of
    PLA_DENSITY, each servo as SERVO_MASS spread evenly through its mesh.
    Links below it and collider meshes are left out."""
    cache = UsdGeom.XformCache()
    to_body = cache.GetLocalToWorldTransform(body).GetInverse()
    parts = []
    prims = iter(Usd.PrimRange(body))
    for prim in prims:
        if prim != body and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prims.PruneChildren()
            continue
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if UsdGeom.Imageable(prim).ComputePurpose() != UsdGeom.Tokens.default_:
            continue
        mesh = UsdGeom.Mesh(prim)
        to_link = np.array(cache.GetLocalToWorldTransform(prim) * to_body)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        points = (np.c_[points, np.ones(len(points))] @ to_link)[:, :3] * 1e3
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        faces, start = [], 0
        for count in counts:
            face = indices[start : start + count]
            faces += [(face[0], face[k], face[k + 1]) for k in range(1, count - 1)]
            start += count
        tri = trimesh.Trimesh(points, faces)
        name = (
            prim.GetName() if prim.GetName() != "Mesh" else prim.GetParent().GetName()
        )
        if name.startswith("sts3215"):
            parts.append((name, *solid_part(tri, mass=SERVO_MASS)))
        else:
            parts.append((name, *solid_part(tri, density=PLA_DENSITY * PRINT_INFILL)))
    return parts


def write_link_masses(stage):
    """Set every link but camera_mount, which write_arm sets, from its meshes;
    return each link's mass in kg."""
    masses = {}
    for body in stage.Traverse():
        if (
            not body.HasAPI(UsdPhysics.RigidBodyAPI)
            or str(body.GetPath()) == CAMERA_MOUNT
        ):
            continue
        parts = link_parts(stage, body)
        assert parts, body.GetPath()
        mass, com, inertia, axes = combine([p[1:] for p in parts])
        api = UsdPhysics.MassAPI(body)
        api.CreateMassAttr().Set(float(mass))
        api.CreateCenterOfMassAttr().Set(Gf.Vec3f(*com))
        api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*inertia))
        api.CreatePrincipalAxesAttr().Set(gf_quat(axes))
        # so101.usda's full tensor takes precedence over the two above in
        # Newton's importer, and is for so101.usda's own masses.
        tensor = body.GetAttribute("newton:inertia")
        if tensor:
            tensor.Block()
        masses[body.GetName()] = float(mass)
    return masses


def mount_colliders(tri):
    """Boxes (center, axes, half extents) in the mount STL frame: the cradle,
    the tab, and the arm between them."""
    lo, hi = CRADLE
    cradle = ((lo + hi) / 2, np.eye(3), (hi - lo) / 2)
    tab_axes = np.column_stack([(1.0, 0.0, 0.0), TAB_ALONG, TAB_NORMAL])
    tab_lo = np.array([TAB_X_RANGE[0], TAB_ALONG_RANGE[0], TAB_BACK])
    tab_hi = np.array([TAB_X_RANGE[1], TAB_ALONG_RANGE[1], TAB_FACE])
    tab = (tab_axes @ ((tab_lo + tab_hi) / 2), tab_axes, (tab_hi - tab_lo) / 2)
    v = tri.vertices
    in_cradle = np.all((v >= lo) & (v <= hi), axis=1)
    local = v @ tab_axes
    in_tab = np.all((local >= tab_lo - 0.01) & (local <= tab_hi + 0.01), axis=1)
    rest = v[~in_cradle & ~in_tab]
    # Keep the box square to the mount's x, like the arm: it is a bent plate
    # of constant width, so only its y-z outline needs fitting.
    to_origin, extents = trimesh.bounds.oriented_bounds_2D(rest[:, 1:])
    frame = np.linalg.inv(to_origin)
    arm_axes = np.eye(3)
    arm_axes[1:, 1:] = frame[:2, :2]
    x0, x1 = rest[:, 0].min(), rest[:, 0].max()
    arm_center = np.array([(x0 + x1) / 2, *frame[:2, 2]])
    arm = (arm_center, arm_axes, np.array([(x1 - x0) / 2, *(extents / 2)]))
    return {"cradle_box": cradle, "tab_box": tab, "arm_box": arm}


def to_frame(box, m):
    center, axes, half = box
    return m[:3, :3] @ center + m[:3, 3], m[:3, :3] @ axes, half


def define_collider(stage, path, box):
    center, axes, half = box
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(2.0)
    cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
    cube.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.0, 0.0)])
    cube.AddTranslateOp().Set(Gf.Vec3d(*(center * 1e-3)))
    cube.AddOrientOp().Set(gf_quat(axes))
    cube.AddScaleOp().Set(Gf.Vec3f(*(np.asarray(half) * 1e-3)))
    # As so101.usda's own gripper colliders, camera_box1 and camera_box2.
    prim = cube.GetPrim()
    for schema in (
        "PhysicsCollisionAPI",
        "NewtonCollisionAPI",
        "MjcCollisionAPI",
        "PhysicsMassAPI",
        "MaterialBindingAPI",
    ):
        prim.AddAppliedSchema(schema)
    prim.CreateRelationship("material:binding:physics", custom=False).SetTargets(
        [Sdf.Path("/so101/Physics/PhysicsMaterial_1")]
    )
    uniform = Sdf.VariabilityUniform
    for name, kind, value, variability in (
        ("mjc:condim", Sdf.ValueTypeNames.Int, 6, uniform),
        ("mjc:group", Sdf.ValueTypeNames.Int, 3, uniform),
        ("mjc:priority", Sdf.ValueTypeNames.Int, 1, uniform),
        ("mjc:solref", Sdf.ValueTypeNames.DoubleArray, [0.01, 1.0], uniform),
        ("newton:contactGap", Sdf.ValueTypeNames.Float, 0.0, Sdf.VariabilityVarying),
        ("physics:mass", Sdf.ValueTypeNames.Float, 0.0, Sdf.VariabilityVarying),
    ):
        prim.CreateAttribute(name, kind, custom=False, variability=variability).Set(
            value
        )


def override(stage, src_attr, value):
    """Set an attribute of the referenced arm, keeping its type."""
    stage.OverridePrim(src_attr.GetPrim().GetPath()).CreateAttribute(
        src_attr.GetName(),
        src_attr.GetTypeName(),
        custom=False,
        variability=src_attr.GetVariability(),
    ).Set(value)


def write_servos(stage, arm):
    """Put SERVO on so101.usda's six MjcActuators and the joints they drive.

    Like bam.to_mujoco, the back-EMF goes into the joint's damping and the
    actuator has no kv. newton:damping is per degree, as the converter wrote it.
    """
    actuators = [p for p in arm.Traverse() if p.GetTypeName() == "MjcActuator"]
    assert len(actuators) == 6, [str(p.GetPath()) for p in actuators]
    for actuator in actuators:
        kp = SERVO["kp"]
        force = SERVO["forcerange"]
        if actuator.GetName() == "gripper":
            force *= GRIPPER_TORQUE_FRACTION
        attrs = {a.GetName(): a for a in actuator.GetAttributes()}
        override(stage, attrs["mjc:gainPrm"], [kp] + [0.0] * 9)
        override(stage, attrs["mjc:biasPrm"], [0.0, -kp] + [0.0] * 8)
        override(stage, attrs["mjc:forceRange:min"], -force)
        override(stage, attrs["mjc:forceRange:max"], force)

        (target,) = actuator.GetRelationship("mjc:target").GetTargets()
        joint = {a.GetName(): a for a in arm.GetPrimAtPath(target).GetAttributes()}
        override(stage, joint["mjc:damping"], SERVO["damping"])
        override(stage, joint["mjc:armature"], SERVO["armature"])
        override(stage, joint["mjc:frictionloss"], SERVO["frictionloss"])
        override(stage, joint["newton:damping"], math.radians(SERVO["damping"]))
        override(stage, joint["newton:armature"], SERVO["armature"])
        override(stage, joint["newton:friction"], SERVO["frictionloss"])


def write_joint_limits(stage, arm):
    """Narrow the arm joints' limits, and their actuators' ctrlRange, to
    JOINT_LIMITS_DEG."""
    joints = {p.GetName(): p for p in arm.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    actuators = {
        p.GetName(): p for p in arm.Traverse() if p.GetTypeName() == "MjcActuator"
    }
    for name, limit in JOINT_LIMITS_DEG.items():
        joint = UsdPhysics.RevoluteJoint(joints[name])
        assert joint.GetUpperLimitAttr().Get() >= limit, name
        override(stage, joint.GetLowerLimitAttr(), -limit)
        override(stage, joint.GetUpperLimitAttr(), limit)
        attrs = {a.GetName(): a for a in actuators[name].GetAttributes()}
        override(stage, attrs["mjc:ctrlRange:min"], -math.radians(limit))
        override(stage, attrs["mjc:ctrlRange:max"], math.radians(limit))


def write_gold(stage, arm):
    """Color every so101.usda material but the black STS3215 servos' gold,
    and write each material's inputs, the servos' black among them, on its
    PreviewSurface shader too: the shader takes them by a connection inside
    an instanced reference, which Kit's RTX follows and OVRTX does not,
    leaving the arm and the servos the shader's default color (2026-10-31).
    The material is made not instanceable so its shader can be written."""
    gold = Gf.Vec3f(
        *(srgb_to_linear(int(GOLD_SRGB_HEX[i : i + 2], 16) / 255) for i in (1, 3, 5))
    )
    for material in arm.GetPrimAtPath("/so101/Materials").GetChildren():
        values = {i.GetBaseName(): i for i in UsdShade.Material(material).GetInputs()}
        over = stage.OverridePrim(material.GetPath())
        over.SetInstanceable(False)
        shader = stage.OverridePrim(material.GetPath().AppendChild("PreviewSurface"))
        for name, given in values.items():
            value = given.Get()
            if name == "diffuseColor" and not material.GetName().startswith("sts3215"):
                value = gold
                over.CreateAttribute(
                    "inputs:diffuseColor", Sdf.ValueTypeNames.Color3f, custom=False
                ).Set(gold)
            shader.CreateAttribute(
                f"inputs:{name}", given.GetTypeName(), custom=False
            ).Set(value)


def write_jaw_friction(stage, arm):
    """Put JAW_FRICTION on the jaws' physics material."""
    jaw = arm.GetPrimAtPath(f"{GRIPPER}/fixed_jaw_box1")
    targets = jaw.GetRelationship("material:binding:physics").GetTargets()
    assert [str(t) for t in targets] == [JAW_MATERIAL], targets
    source = arm.GetPrimAtPath(JAW_MATERIAL)
    for name, key in (
        ("physics:staticFriction", "static"),
        ("physics:dynamicFriction", "dynamic"),
    ):
        override(stage, source.GetAttribute(name), JAW_FRICTION[key])
    material = stage.OverridePrim(JAW_MATERIAL)
    material.AddAppliedSchema("PhysxMaterialAPI")
    material.CreateAttribute(
        "physxMaterial:frictionCombineMode",
        Sdf.ValueTypeNames.Token,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set(PLA_FRICTION_COMBINE)


def write_simulator_variants(stage, arm):
    """The "simulator" variant set; see the module docstring. /so101/Physics
    stays: besides the actuators it holds the colliders' physics materials."""
    actuators = [
        str(p.GetPath()) for p in arm.Traverse() if p.GetTypeName() == "MjcActuator"
    ]
    assert len(actuators) == 6, actuators
    off = (*actuators, "/so101/Geometry/base/PhysicsFixedJoint")
    assert arm.GetPrimAtPath(off[-1]).IsValid(), off[-1]
    simulator = stage.GetDefaultPrim().GetVariantSets().AddVariantSet("simulator")
    simulator.AddVariant("newton")
    simulator.AddVariant("isaaclab")
    simulator.SetVariantSelection("isaaclab")
    with simulator.GetVariantEditContext():
        for path in off:
            stage.OverridePrim(path).SetActive(False)
    simulator.SetVariantSelection("newton")


def write_arm(arm, mount_tri):
    mount_to_gripper, webcam_to_gripper = frames(arm)
    stage = new_stage(OUT_DIR / "so_follower_12v_vinmooog.usda", "so101")
    root = stage.GetDefaultPrim()
    root.GetReferences().AddReference(os.path.relpath(SO101, OUT_DIR))

    for name in (
        "wrist_roll_follower_so101_camera_mount",
        "camera_box1",
        "camera_box2",
    ):
        stage.OverridePrim(f"{CAMERA_MOUNT}/{name}").SetActive(False)

    stage.OverridePrim(FOLLOWER).SetActive(False)
    insert = UsdGeom.Xform.Define(stage, INSERT)
    insert.AddTransformOp().Set(
        UsdGeom.Xformable(arm.GetPrimAtPath(FOLLOWER)).GetLocalTransformation()
    )
    insert.GetPrim().GetReferences().AddReference("./wrist_camera_insert.usdc")
    jaw_look = UsdShade.MaterialBindingAPI(arm.GetPrimAtPath(FOLLOWER))
    UsdShade.MaterialBindingAPI.Apply(stage.OverridePrim(f"{INSERT}/Mesh")).Bind(
        UsdShade.Material(
            stage.GetPrimAtPath(jaw_look.GetDirectBindingRel().GetTargets()[0])
        )
    )

    mount = UsdGeom.Xform.Define(stage, f"{CAMERA_MOUNT}/webcam_mount")
    mount.AddTransformOp().Set(to_gf(mount_to_gripper, 1e-3))
    mount.GetPrim().GetReferences().AddReference("./webcam_mount_wrist.usdc")
    # Outside /so101/Materials, which write_gold recolors.
    black = define_material(
        stage, "/so101/Looks/PLABlack", PLA_BLACK_SRGB, PLA_BLACK_ROUGHNESS
    )
    UsdShade.MaterialBindingAPI.Apply(
        stage.OverridePrim(f"{CAMERA_MOUNT}/webcam_mount/Mesh")
    ).Bind(black)
    webcam = UsdGeom.Xform.Define(stage, f"{CAMERA_MOUNT}/webcam")
    webcam.AddTransformOp().Set(to_gf(webcam_to_gripper, 1e-3))
    webcam.GetPrim().GetReferences().AddReference("./vinmooog_webcam.usda")
    tilt = x_turn(OPTICS_TILT_DEG)
    UsdGeom.Xform.Define(stage, OPTICS).AddTransformOp().Set(to_gf(tilt))

    length, height, depth = WEBCAM_BODY
    webcam_box = to_frame(
        (
            np.array([0.0, 0.0, WEBCAM_BEZEL[1] + depth / 2]),
            np.eye(3),
            np.array([length, height, depth]) / 2,
        ),
        webcam_to_gripper,
    )
    define_collider(stage, f"{CAMERA_MOUNT}/webcam_box", webcam_box)
    for name, box in mount_colliders(mount_tri).items():
        define_collider(
            stage, f"{CAMERA_MOUNT}/{name}", to_frame(box, mount_to_gripper)
        )

    mount_in_gripper = mount_tri.copy()
    mount_in_gripper.apply_transform(mount_to_gripper)
    mass, mount_mass, com, inertia, axes = mass_properties(mount_in_gripper, webcam_box)
    links = write_link_masses(stage)
    links["camera_mount"] = float(mass)
    body = stage.GetPrimAtPath(CAMERA_MOUNT)
    body.GetAttribute("physics:mass").Set(float(mass))
    body.GetAttribute("physics:centerOfMass").Set(Gf.Vec3f(*com))
    body.GetAttribute("physics:diagonalInertia").Set(Gf.Vec3f(*inertia))
    body.GetAttribute("physics:principalAxes").Set(gf_quat(axes))

    lens = webcam_to_gripper[:3, 3] * 1e-3
    root.SetCustomDataByKey(
        "wrist_camera",
        {
            **WEBCAM_CAMERA,
            "prim": OPTICS.removeprefix("/so101/"),
            "optics_tilt_deg": OPTICS_TILT_DEG,
            "lens_in_gripper_m": Gf.Vec3d(*lens),
            "mount": "TheRobotStudio Wrist_Cam_Mount_Vinmooog_Webcam, one M3 x 12",
            "mount_mass_kg": float(mount_mass),
            "mount_material": MOUNT_MATERIAL,
            "webcam_mass_kg": WEBCAM_MASS,
        },
    )
    write_gold(stage, arm)
    write_jaw_friction(stage, arm)
    write_servos(stage, arm)
    write_joint_limits(stage, arm)
    write_simulator_variants(stage, arm)
    root.SetCustomDataByKey("joint_limits_deg", JOINT_LIMITS_DEG)
    root.SetCustomDataByKey(
        "servo",
        {**SERVO, "gripper_torque_fraction": GRIPPER_TORQUE_FRACTION},
    )
    root.SetCustomDataByKey(
        "masses",
        {
            "print_infill": PRINT_INFILL,
            "pla_density_kg_m3": PLA_DENSITY,
            "servo_mass_kg": SERVO_MASS,
            "links_kg": links,
        },
    )
    root.SetCustomDataByKey("sources", SOURCES)
    save(stage)
    view = (webcam_to_gripper @ tilt)[:3, :3] @ (0.0, 0.0, -1.0)
    print(
        f"lens at {np.round(lens, 4)} m in the gripper frame, looking along "
        f"{np.round(view, 3)}; camera_mount {mass * 1000:.1f} g "
        f"(mount {mount_mass * 1000:.1f} g at {PRINT_INFILL:.0%} infill, webcam "
        f"{WEBCAM_MASS * 1000:.0f} g)"
    )
    for name, kg in links.items():
        print(f"{name}: {kg * 1000:.1f} g")
    print(f"arm: {sum(links.values()) * 1000:.1f} g")


def main():
    if not SO101.exists():
        raise SystemExit(
            f"{SO101} is missing; run uv run assets/robots/so_follower/fetch_so_arm.py newton_robotstudio_so101"
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arm = Usd.Stage.Open(str(SO101))
    mount = load_mount()
    write_webcam(webcam_parts())
    write_mount(mount)
    write_insert(load_insert())
    write_arm(arm, mount)


if __name__ == "__main__":
    main()
