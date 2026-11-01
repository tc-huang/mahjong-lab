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
# dependencies = ["defusedxml", "manifold3d==3.5.4", "networkx", "numpy", "opencv-python==4.13.0.92", "rtree", "scipy", "shapely", "trimesh==4.11.1", "usd-core==25.11"]
# ///
"""Check the zero-pose jig of build_zero_jig.py on the SO-100 and the SO-101.

The SO-101 is newton-assets' so101.usda, with its own fixed jaw, and the arm
as built here, with the SO-100's camera insert, the mount and the webcam. The
SO-100 is The Robot Studio's so100.urdf, posed at the SO-101's zero: its
upper arm, forearm and wrist at the same pitch, and its gripper hinge the same
way with the moving jaw on top. Then:

- each pad's servo face, and the gripper servo's bottom under the stem, is
  where the jig puts it on both arms, to within FACE_TOL;
- the bases' bottom LOCATOR_HEIGHT, where the locator touches, is the same
  outline on both;
- no stand reaches into either arm, but for touching the pads' servos and
  the base, and each stays CLEARANCE off everything else, the fixed jaws'
  holes around the stem STEM_CLEARANCE;
- each stand prints upright without supports: no face above the bed looks
  down more steeply than OVERHANG_DEG from vertical.
- with the torque off, the arm as built here presses on pads B, C and D, by
  its links' masses and centres of mass; it prints each joint's gravity
  torque, which has to beat the servo's gearbox to settle the arm on its own;
- each stand, alone and loaded by the arm, tilts MIN_TIP_DEG before it tips
  over; it prints the push on pad A that tips or slides the rear stand.

--render draws both stands under the SO-100 from the right and from the
front right.

Usage:
    uv run assets/robots/so_follower/fetch_so_arm.py
    uv run assets/robots/so_follower/build_so_follower.py
    uv run assets/robots/so_follower/build_zero_jig.py
    uv run assets/robots/so_follower/check_zero_jig.py [--render FILE]
"""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import trimesh
from build_zero_jig import (
    ARM_USD,
    CASE,
    LOBE_FRONT_X,
    LOCATOR_HEIGHT,
    OUT_DIR,
    OUTPUTS,
    PADS,
    STEM_GAP,
    STEM_XY,
    load_arm,
    pad,
)
from defusedxml import ElementTree
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.optimize import brentq
from shapely.geometry import Polygon
from shapely.ops import unary_union

SO101_USD = OUT_DIR / "upstream/newton_robotstudio_so101/usd_structured/so101.usda"
SO100_URDF = OUT_DIR / "upstream/therobotstudio_so100/so100.urdf"
JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
# The links holding the datum servos, by the jig's names for the servos.
SO100_SERVOS = {
    "lift": "shoulder",
    "elbow": "upper_arm",
    "wrist_flex": "lower_arm",
    "gripper": "gripper",
}
# Each servo face the jig touches: the pads', and the gripper servo's bottom
# end for the stem.
FACES = {
    **{name: (servo, axis, sign) for name, (servo, axis, sign, _) in PADS.items()},
    "D": ("gripper", 0, -1),
}
FACE_TOL = 0.25
OUTLINE_IOU = 0.99
TOUCH = 0.25
CLEARANCE = 1.5
STEM_CLEARANCE = STEM_GAP - 0.1
# Steepest a downward face may be, from vertical, to print without supports.
OVERHANG_DEG = 45.0
# For the statics: a stand weighs PLA_DENSITY x FILL per mm3, slides on the
# table at MU times its load, and must tilt MIN_TIP_DEG before it tips over.
# FILL and MU are rough guesses.
GRAVITY = 9.81
PLA_DENSITY = 1.24e-6
FILL = 0.5
MU = 0.3
MIN_TIP_DEG = 10.0
SAMPLES = 60000


def rotation(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def transform(r, t):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, t
    return m


def urdf_origin(element):
    """A URDF origin as a 4 x 4, in mm."""
    if element is None:
        return np.eye(4)
    r, p, y = (float(v) for v in element.get("rpy", "0 0 0").split())
    xyz = [float(v) * 1000 for v in element.get("xyz", "0 0 0").split()]
    return transform(
        rotation([0, 0, 1], y) @ rotation([0, 1, 0], p) @ rotation([1, 0, 0], r),
        xyz,
    )


class Urdf:
    """A serial URDF arm and its visual meshes, in mm."""

    def __init__(self, path):
        root = ElementTree.parse(path).getroot()
        self.joints = {}
        for j in root.findall("joint"):
            limit = j.find("limit")
            self.joints[j.get("name")] = {
                "parent": j.find("parent").get("link"),
                "child": j.find("child").get("link"),
                "origin": urdf_origin(j.find("origin")),
                "axis": np.array([float(v) for v in j.find("axis").get("xyz").split()]),
                "limits": (float(limit.get("lower")), float(limit.get("upper"))),
            }
        self.visuals = {}
        for link in root.findall("link"):
            for v in link.findall("visual"):
                mesh = trimesh.load(
                    path.parent / v.find("geometry/mesh").get("filename")
                )
                if mesh.extents.max() < 5:
                    mesh.apply_scale(1000)
                self.visuals.setdefault(link.get("name"), []).append(
                    (
                        urdf_origin(v.find("origin")),
                        Path(v.find("geometry/mesh").get("filename")).name,
                        mesh,
                    )
                )

    def pose(self, q):
        """Each link's frame, and each joint's point and axis."""
        links = {self.joints[JOINTS[0]]["parent"]: np.eye(4)}
        axes = {}
        for name in JOINTS:
            j = self.joints[name]
            m = links[j["parent"]] @ j["origin"]
            axes[name] = (m[:3, 3], m[:3, :3] @ j["axis"])
            links[j["child"]] = m @ transform(rotation(j["axis"], q[name]), [0, 0, 0])
        return links, axes

    def meshes(self, q, frame):
        links, _ = self.pose(q)
        return [
            (link, name, mesh.copy().apply_transform(frame @ links[link] @ o))
            for link, visuals in self.visuals.items()
            for o, name, mesh in visuals
        ]


def jig_frame(axes, base_meshes_z, forward_sign=1.0):
    """The jig's frame from an arm's: origin on the shoulder_pan axis at the
    base's bottom, +z along the axis, +x away from it through the
    shoulder_lift axis (times forward_sign)."""
    (pan, up), (lift, lift_axis) = axes["shoulder_pan"], axes["shoulder_lift"]
    up = up / np.linalg.norm(up) * np.sign(up[np.argmax(np.abs(up))])
    x = np.cross(lift_axis, up)
    x /= np.linalg.norm(x)
    if (lift - pan) @ x * forward_sign < 0:
        x = -x
    r = np.stack([x, np.cross(up, x), up])
    m = transform(r, -r @ pan)
    m[2, 3] -= base_meshes_z(m)
    return m


def pitch(axes, frame, a, b):
    """Degrees above forward of the line from joint a's axis to joint b's."""
    p = [frame[:3, :3] @ axes[n][0] + frame[:3, 3] for n in (a, b)]
    v = p[1] - p[0]
    return math.degrees(math.atan2(v[2], v[0]))


def pose_so100(so100, so101_pitch):
    """The SO-100's joint angles at the SO-101's zero, and its jig frame."""
    q = {n: sum(so100.joints[n]["limits"]) / 2 for n in JOINTS}
    q["shoulder_pan"] = 0.0
    q["gripper"] = so100.joints["gripper"]["limits"][0]

    def frame_of(q):
        def base_z(m):
            return min(
                mesh.bounds[0, 2]
                for link, _, mesh in so100.meshes(q, m)
                if link == so100.joints["shoulder_pan"]["parent"]
            )

        return jig_frame(so100.pose(q)[1], base_z)

    for (a, b), joint in zip(
        so101_pitch, ("shoulder_lift", "elbow_flex", "wrist_flex")
    ):

        def error(x, joint=joint, a=a, b=b):
            qq = {**q, joint: x}
            d = pitch(so100.pose(qq)[1], frame_of(qq), a, b) - so101_pitch[(a, b)]
            return (d + 180) % 360 - 180

        xs = np.linspace(*so100.joints[joint]["limits"], 401)
        e = np.array([abs(error(x)) for x in xs])
        x0 = xs[int(np.argmin(e))]
        step = xs[1] - xs[0]
        q[joint] = brentq(error, x0 - step, x0 + step)
    return q, frame_of


def roll_so100(so100, q, frame_of, hinge, jaw_up):
    """wrist_roll such that the gripper hinge runs along hinge, the moving
    jaw on the side jaw_up says."""
    best = None
    for x in np.radians(np.arange(-180, 180, 0.05)):
        qq = {**q, "wrist_roll": x}
        m = frame_of(qq)
        _, axes = so100.pose(qq)
        h = m[:3, :3] @ axes["gripper"][1]
        err = 1 - abs(h @ hinge)
        if best is None or err < best[0]:
            best = (err, x)
    for x in (best[1], best[1] + math.pi):
        qq = {**q, "wrist_roll": x}
        m = frame_of(qq)
        z = {
            link: np.mean(
                [mesh.centroid[2] for l2, _, mesh in so100.meshes(qq, m) if l2 == link]
            )
            for link in ("jaw", "gripper")
        }
        if (z["jaw"] > z["gripper"]) == jaw_up:
            return qq, m
    raise AssertionError("no wrist_roll puts the moving jaw on the right side")


def usd_meshes(path, to_jig):
    """(body, prim name, trimesh in the jig's frame) of the active meshes."""
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    out = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.IsActive():
            continue
        if UsdGeom.Imageable(prim).ComputePurpose() == UsdGeom.Tokens.guide:
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), float) * 1000
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        faces, i = [], 0
        for c in counts:
            faces += [
                [indices[i], indices[i + k], indices[i + k + 1]]
                for k in range(1, c - 1)
            ]
            i += c
        m = np.asarray(cache.GetLocalToWorldTransform(prim)).T
        m[:3, 3] *= 1000
        body = prim
        while not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        t = trimesh.Trimesh(points, np.array(faces), process=False)
        t.apply_transform(to_jig @ m)
        out.append((body.GetName(), prim.GetName(), t))
    return out


def usd_joint_axes(path, to_jig):
    """Each revolute joint's point and axis, in the jig's frame."""
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    axes = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        body0 = stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0])
        local = Gf.Matrix4d().SetRotate(Gf.Quatd(joint.GetLocalRot0Attr().Get()))
        local.SetTranslateOnly(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
        frame = np.asarray(local * cache.GetLocalToWorldTransform(body0))
        axis = frame["XYZ".index(joint.GetAxisAttr().Get())][:3]
        point = frame[3, :3] * 1000
        axes[prim.GetName()] = (
            to_jig[:3, :3] @ point + to_jig[:3, 3],
            to_jig[:3, :3] @ axis,
        )
    return axes


def link_masses(path, to_jig):
    """Each rigid body's (path, mass in kg, centre of mass in the jig's frame)."""
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    out = []
    for prim in stage.Traverse():
        if not (
            prim.HasAPI(UsdPhysics.MassAPI) and prim.HasAPI(UsdPhysics.RigidBodyAPI)
        ):
            continue
        api = UsdPhysics.MassAPI(prim)
        m = np.asarray(cache.GetLocalToWorldTransform(prim)).T
        com = m[:3, :3] @ np.asarray(api.GetCenterOfMassAttr().Get()) + m[:3, 3]
        out.append(
            (
                str(prim.GetPath()),
                api.GetMassAttr().Get(),
                to_jig[:3, :3] @ (com * 1000) + to_jig[:3, 3],
            )
        )
    return out


def pad_loads(masses, axes, pads):
    """The forces in N on pads B, C and D, and the gravity torques in N m about
    shoulder_lift, elbow_flex and wrist_flex, by moments about each axis in
    the xz plane. pads gives each pad's x."""
    x_lift, x_elbow, x_flex = (
        axes[n][0][0] for n in ("shoulder_lift", "elbow_flex", "wrist_flex")
    )

    def group(name):
        return [
            (m * GRAVITY, c[0])
            for path, m, c in masses
            if path.split("/")[-1] == name or (name == "wrist" and "/wrist/" in path)
        ]

    hand, fore, upper = group("wrist"), group("lower_arm"), group("upper_arm")
    t_flex = sum(w * (x - x_flex) for w, x in hand)
    f_d = t_flex / (pads["D"] - x_flex)
    on_fore = sum(w for w, _ in hand) - f_d
    t_elbow = sum(w * (x - x_elbow) for w, x in fore) + on_fore * (x_flex - x_elbow)
    f_c = t_elbow / (pads["C"] - x_elbow)
    on_upper = sum(w for w, _ in fore) + on_fore - f_c
    t_lift = sum(w * (x - x_lift) for w, x in upper) + on_upper * (x_elbow - x_lift)
    f_b = t_lift / (pads["B"] - x_lift)
    return {"B": f_b, "C": f_c, "D": f_d}, {
        "shoulder_lift": t_lift / 1000,
        "elbow_flex": t_elbow / 1000,
        "wrist_flex": t_flex / 1000,
    }


def tip_angle(stand, loads=()):
    """Degrees the stand tilts before its centre of mass, and the pads' loads
    (N, x, y, z), leave its footprint."""
    weight = stand.volume * PLA_DENSITY * FILL * GRAVITY
    points = [(weight, *stand.center_mass)] + list(loads)
    total = sum(p[0] for p in points)
    cg = sum(np.array(p[1:]) * p[0] for p in points) / total
    foot = Polygon(stand.vertices[stand.vertices[:, 2] < 0.01][:, :2]).convex_hull
    from shapely.geometry import Point

    inside = foot.exterior.distance(Point(cg[:2]))
    return math.degrees(math.atan2(inside, cg[2])), total, cg, foot


def face_offset(servo_frame, mesh, axis, sign):
    """How far mesh's case face (axis, sign) stands out of the jig's, in mm."""
    v = trimesh.transform_points(mesh.vertices, np.linalg.inv(servo_frame))
    near = v[
        np.all(
            np.abs(v[:, [i for i in range(3) if i != axis]])
            <= CASE[[i for i in range(3) if i != axis]] + 0.1,
            axis=1,
        )
    ]
    return (
        sign * (near[:, axis].max() if sign > 0 else near[:, axis].min()) - CASE[axis]
    )


def bottom_outline(meshes):
    polys = []
    for mesh in meshes:
        section = mesh.section(
            plane_origin=[0, 0, LOCATOR_HEIGHT / 2], plane_normal=[0, 0, 1]
        )
        if section is not None:
            polys += list(section.to_2D(to_2D=np.eye(4))[0].polygons_full)
    union = unary_union(polys)
    return Polygon(max(getattr(union, "geoms", [union]), key=lambda g: g.area).exterior)


def clashes(stand, meshes, touching):
    """For each mesh, the deepest it goes into the stand (> 0) or the closest
    it comes (< 0), in mm, for the ones over their limit."""
    lo, hi = stand.bounds[0] - CLEARANCE - 1, stand.bounds[1] + CLEARANCE + 1
    out = []
    for body, name, mesh in meshes:
        points, _ = trimesh.sample.sample_surface(mesh, SAMPLES, seed=0)
        points = np.vstack([mesh.vertices, points])
        points = points[np.all((points > lo) & (points < hi), axis=1)]
        if not len(points):
            continue
        depth = trimesh.proximity.signed_distance(stand, points).max()
        limit = TOUCH if touching(body, name) else -CLEARANCE
        if body in ("gripper", "jaw") or "camera" in name or "webcam" in name:
            limit = max(limit, -STEM_CLEARANCE)
        if depth > limit:
            out.append((body, name, depth, limit))
    return out


def render(
    meshes, stands, view, labels=(), size=(900, 700), scale=2.2, centre=(150, 0, 120)
):
    d = np.asarray(view, float) / np.linalg.norm(view)
    r = np.cross([0, 0, 1], d)
    r /= np.linalg.norm(r)
    u = np.cross(d, r)
    light = np.array([0.4, -0.3, 0.85]) / np.linalg.norm([0.4, -0.3, 0.85])
    img = np.full((size[1], size[0], 3), 255, np.uint8)
    tris = []
    for mesh, colour in [(m, (190, 190, 190)) for m in meshes] + [
        (s, (40, 140, 255)) for s in stands
    ]:
        v = mesh.vertices - centre
        uv = np.c_[size[0] / 2 + scale * v @ r, size[1] / 2 - scale * v @ u]
        n = mesh.face_normals
        shade = 0.45 + 0.55 * np.abs(n @ light)
        for i in np.flatnonzero(n @ d > 0):
            tris.append(
                (
                    (v[mesh.faces[i]] @ d).mean(),
                    uv[mesh.faces[i]],
                    tuple(int(c * shade[i]) for c in colour),
                )
            )
    for _, uv, colour in sorted(tris, key=lambda t: t[0]):
        cv2.fillPoly(img, [np.round(uv).astype(np.int32)], colour)
    for text, point, offset in labels:
        v = np.asarray(point) - centre
        at = np.array(
            [size[0] / 2 + scale * v @ r, size[1] / 2 - scale * v @ u]
        ).astype(int)
        end = at + offset
        cv2.line(
            img,
            tuple(int(c) for c in at),
            tuple(int(c) for c in end),
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            text,
            (int(end[0]) + 4, int(end[1]) + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
    return img


def cut(meshes, y):
    """The meshes' halves at and beyond y, seen from -y: a section."""
    out = []
    for mesh in meshes:
        half = mesh.slice_plane([0, y, 0], [0, 1, 0], cap=True)
        if half is not None and len(half.faces):
            out.append(half)
    return out


def draw(arms, stands, frames, path):
    """The overview, the SO-100 on the stands from the right and from the
    front right, at path, and the details, at path's stem + _detail: the
    stands alone, and sections through pads A and B on the arm as built here,
    and through pads C and D on it and on the SO-101's own jaw."""

    def label(face, offset=(40, 40)):
        servo, axis, sign = FACES[face]
        point = np.zeros(3)
        point[axis] = sign * CASE[axis]
        return (
            face,
            frames[servo][:3, :3] @ point + frames[servo][:3, 3],
            np.array(offset),
        )

    def caption(image, text):
        cv2.putText(
            image,
            text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        return image

    so100 = [m for _, _, m in arms["SO-100"]]
    here = [m for _, _, m in arms["SO-101 as built here"]]
    so101 = [m for _, _, m in arms["SO-101"]]
    jig = list(stands.values())
    labels = [label(face) for face in FACES]
    overview = np.hstack(
        [
            caption(render(so100, jig, (0, -1, 0), labels), "SO-100, from the right"),
            caption(
                render(so100, jig, (0.6, -0.7, 0.4), labels),
                "SO-100, from the front right",
            ),
        ]
    )
    close = {"size": (700, 700), "scale": 5.0}
    stem = STEM_XY[1]
    detail = np.vstack(
        [
            np.hstack(
                [
                    caption(
                        render(
                            [],
                            jig,
                            (0.6, -0.7, 0.4),
                            [label(f, (40, -40)) for f in FACES],
                            size=(700, 700),
                            scale=1.7,
                        ),
                        "the stands",
                    ),
                    caption(
                        render(
                            cut(here, 0),
                            cut(jig, 0),
                            (0, -1, 0),
                            [label("A"), label("B")],
                            centre=(55, 0, 170),
                            **close,
                        ),
                        "pads A, B, cut at y 0, as built here",
                    ),
                ]
            ),
            np.hstack(
                [
                    caption(
                        render(
                            cut(here, stem),
                            cut(jig, stem),
                            (0, -1, 0),
                            [label("C"), label("D")],
                            centre=(240, 0, 215),
                            **close,
                        ),
                        f"pads C, D, cut at y {stem}, as built here",
                    ),
                    caption(
                        render(
                            cut(so101, stem),
                            cut(jig, stem),
                            (0, -1, 0),
                            [label("D")],
                            centre=(270, 0, 215),
                            **close,
                        ),
                        f"pad D, cut at y {stem}, SO-101 jaw",
                    ),
                ]
            ),
        ]
    )
    return {path: overview, path.with_name(f"{path.stem}_detail{path.suffix}"): detail}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--render", type=Path)
    args = parser.parse_args()

    to_jig, frames = load_arm()
    stands = {name: trimesh.load(path) for name, path in OUTPUTS.items()}
    arms = {
        "SO-101 as built here": usd_meshes(ARM_USD, to_jig),
        "SO-101": usd_meshes(SO101_USD, to_jig),
    }

    so101 = arms["SO-101"]
    axes101 = usd_joint_axes(SO101_USD, to_jig)
    so101_pitch = {
        (a, b): pitch(axes101, np.eye(4), a, b)
        for a, b in (
            ("shoulder_lift", "elbow_flex"),
            ("elbow_flex", "wrist_flex"),
            ("wrist_flex", "wrist_roll"),
        )
    }
    hinge = axes101["gripper"][1] / np.linalg.norm(axes101["gripper"][1])
    jaw_up = np.mean(
        [m.centroid[2] for b, _, m in so101 if b == "moving_jaw_so101_v1"]
    ) > np.mean([m.centroid[2] for b, _, m in so101 if b == "gripper"])

    so100 = Urdf(SO100_URDF)
    q, frame_of = pose_so100(so100, so101_pitch)
    q, frame100 = roll_so100(so100, q, frame_of, hinge, jaw_up)
    arms["SO-100"] = so100.meshes(q, frame100)
    print(
        "SO-100 at the SO-101's zero, so100.urdf's angles in degrees: "
        + ", ".join(f"{n} {math.degrees(q[n]):.1f}" for n in JOINTS[1:5])
    )

    failed = []
    print(f"servo faces, SO-100 against SO-101 (limit {FACE_TOL} mm):")
    for face, (servo, axis, sign) in FACES.items():
        motor = next(
            m
            for link, name, m in arms["SO-100"]
            if link == SO100_SERVOS[servo] and "Motor" in name
        )
        offset = face_offset(frames[servo], motor, axis, sign)
        print(
            f"  {face}: {servo} {'xyz'[axis]}{'+' if sign > 0 else '-'} face stands out {offset:+.2f} mm"
        )
        if abs(offset) > FACE_TOL:
            failed.append(f"face {face}")

    outlines = {
        "SO-101": bottom_outline([m for body, _, m in so101 if body == "base"]),
        "SO-100": bottom_outline(
            [m for link, _, m in arms["SO-100"] if link == "base"]
        ),
    }
    a, b = (o.convex_hull for o in outlines.values())
    iou = a.intersection(b).area / a.union(b).area
    print(
        f"base outline at z {LOCATOR_HEIGHT / 2:g}: convex hull IoU {iou:.3f} (want {OUTLINE_IOU} or more)"
    )
    if iou < OUTLINE_IOU:
        failed.append("base outline")
    for arm, outline in outlines.items():
        front = outline.bounds[2]
        print(f"  {arm}: lobes' front at x {front:.2f} (jig {LOBE_FRONT_X})")
        if abs(front - LOBE_FRONT_X) > FACE_TOL:
            failed.append(f"{arm} lobes")

    for name, stand in stands.items():
        down = (
            stand.face_normals[:, 2] < -math.sin(math.radians(90 - OVERHANG_DEG)) - 1e-6
        )
        lifted = stand.triangles_center[:, 2] > 0.01
        area = stand.area_faces[down & lifted].sum()
        print(f"{name}: {area:.0f} mm2 overhanging more than {OVERHANG_DEG:g} deg")
        if area > 0:
            failed.append(f"{name} overhang")

    masses = link_masses(ARM_USD, to_jig)
    pads = {
        name: float(np.mean(pad(frames, name).bounding_box()[0::3]))
        for name in ("B", "C")
    }
    pads["D"] = STEM_XY[0]
    loads, torques = pad_loads(masses, usd_joint_axes(ARM_USD, to_jig), pads)
    print(
        "loads with the torque off, as built here: "
        + ", ".join(f"pad {k} {v:.2f} N" for k, v in loads.items())
    )
    print(
        "  gravity torques the gearboxes must yield to: "
        + ", ".join(f"{k} {v:.3f} N m" for k, v in torques.items())
    )
    if min(loads.values()) <= 0:
        failed.append("pad loads")
    tops = {
        "B": (pads["B"], 0.0, pad(frames, "B").bounding_box()[5]),
        "C": (pads["C"], 0.0, pad(frames, "C").bounding_box()[5]),
        "D": (STEM_XY[0], STEM_XY[1], stands["front"].bounds[1][2]),
    }
    carried = {"rear": "B", "front": "CD"}
    for name, stand in stands.items():
        alone, weight, _, _ = tip_angle(stand)
        loaded, total, cg, foot = tip_angle(
            stand, [(loads[k], *tops[k]) for k in carried[name]]
        )
        print(
            f"{name}: {weight:.2f} N; tips at {alone:.0f} deg alone, {loaded:.0f} deg under the arm (want {MIN_TIP_DEG:g} or more)"
        )
        if min(alone, loaded) < MIN_TIP_DEG:
            failed.append(f"{name} tips")
        if name == "rear":
            a = pad(frames, "A").bounding_box()
            height = (a[2] + a[5]) / 2
            tip = total * (foot.bounds[2] - cg[0]) / height
            print(
                f"  a push on pad A tips it at {tip:.1f} N and slides it at {MU * total:.1f} N (mu {MU})"
            )

    def touching(body, name):
        return name.startswith("sts3215") or "Motor" in name or body in ("base",)

    for arm, meshes in arms.items():
        for stand_name, stand in stands.items():
            bad = clashes(stand, meshes, touching)
            for body, name, depth, limit in bad:
                print(
                    f"  {arm}, {stand_name} stand: {body}/{name} {'into' if depth > 0 else 'off'} it {abs(depth):.2f} mm (limit {limit:+.2f})"
                )
                failed.append(f"{arm} {stand_name} {name}")
        print(f"{arm}: {'clear' if not any(arm in f for f in failed) else 'clashes'}")

    if args.render:
        for path, image in draw(arms, stands, frames, args.render).items():
            cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(f"wrote {path}")
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))
    print("ok")


if __name__ == "__main__":
    main()
