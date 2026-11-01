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
# dependencies = ["defusedxml", "manifold3d==3.5.4", "networkx", "numpy", "opencv-python==4.13.0.92", "rtree", "scikit-image", "scipy", "shapely", "trimesh==4.11.1", "usd-core==25.11"]
# ///
"""Find each arm joint's hard stops on the meshes, and check the joint ranges
of build_so_follower.py against them.

On the arm as built here and on the SO-100 posed at its zero, as
check_zero_jig.py poses it, one joint turns at a time from the zero pose, the
others held there, in STEP degree steps either way, until the link it moves
and the link it hangs from overlap OVERLAP mm3 more than at the zero pose:
that is the hard stop. Two more angles come of the same turn: where anything
past the joint first meets anything before it, and where it first meets the
table. Those two depend on the other joints and are not limits, only
reported. A mesh that is not a closed solid, like the SO-100's lower arm, is
remeshed from 0.4 mm voxels first.

Then every joint's range in JOINT_LIMITS_DEG has to stay MARGIN inside both
arms' hard stops, except where OWN_STOP_ONLY says only this arm's stop
counts, with no margin. Angles are the simulator's: positive as
scripts/real/so_follower_zero_pose.py prints them.

Usage:
    uv run assets/robots/so_follower/fetch_so_arm.py
    uv run assets/robots/so_follower/build_so_follower.py
    uv run assets/robots/so_follower/check_joint_stops.py
"""

import math

import manifold3d as mf
import numpy as np
import trimesh
from build_so_follower import JOINT_LIMITS_DEG
from build_zero_jig import load_arm
from check_zero_jig import (
    ARM_USD,
    JOINTS,
    SO100_URDF,
    SO101_USD,
    Urdf,
    pitch,
    pose_so100,
    roll_so100,
    rotation,
    usd_joint_axes,
    usd_meshes,
)
from pxr import Usd, UsdGeom, UsdPhysics

STEP = 0.5
LIMIT = 200.0
OVERLAP = 5.0
MARGIN = 3.5
# elbow_flex reaches the owner's rest pose at 90 degrees: this arm's forearm
# meets its upper arm past 90.5, the SO-100's at 90. so_follower_home.py
# still pushes the real arm to its stops and notes one inside the range.
OWN_STOP_ONLY = {"elbow_flex"}
VOXEL = 0.4
TABLE = mf.Manifold.cube([2000, 2000, 100]).translate([-1000, -1000, -100.5])


def solid(mesh):
    t = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    m = mf.Manifold(
        mf.Mesh(
            vert_properties=np.asarray(t.vertices, np.float32),
            tri_verts=np.asarray(t.faces, np.uint32),
        )
    )
    if m.status() == mf.Error.NoError and m.volume() > 0:
        return m
    voxels = t.voxelized(VOXEL).fill()
    remeshed = voxels.marching_cubes
    remeshed.apply_transform(voxels.transform)
    return mf.Manifold(
        mf.Mesh(
            vert_properties=np.asarray(remeshed.vertices, np.float32),
            tri_verts=np.asarray(remeshed.faces, np.uint32),
        )
    )


def union(parts):
    return mf.Manifold.batch_boolean(parts, mf.OpType.Add)


def turn(point, axis, degrees):
    r = rotation(axis, math.radians(degrees))
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, point - r @ point
    return m[:3, :].tolist()


def first(still, moving, point, axis, sign, base=None):
    """The first angle, signed, where moving turned about the axis overlaps
    still OVERLAP mm3 more than at 0, or None within LIMIT."""
    base = (still ^ moving).volume() if base is None else base
    for k in range(1, int(LIMIT / STEP) + 1):
        a = sign * k * STEP
        if (still ^ moving.transform(turn(point, axis, a))).volume() - base > OVERLAP:
            return a
    return None


def stops(parent, child, before, after, point, axis):
    """{sign: (hard stop, chain, table)} for sign in +1, -1."""
    return {
        s: (
            first(parent, child, point, axis, s),
            first(before, after, point, axis, s),
            first(TABLE, after, point, axis, s, base=0.0),
        )
        for s in (1, -1)
    }


def arm_here(to_jig):
    """For each joint: (parent link, child link, everything before, everything
    after) as solids, and its point and axis, for the arm as built here."""
    stage = Usd.Stage.Open(str(ARM_USD))
    bodies = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.IsActive():
            continue
        if UsdGeom.Imageable(prim).ComputePurpose() == UsdGeom.Tokens.guide:
            continue
        while not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim = prim.GetParent()
        bodies.append(str(prim.GetPath()))
    solids = [solid(m) for _, _, m in usd_meshes(ARM_USD, to_jig)]
    links = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(prim)
            links[prim.GetName()] = (
                str(j.GetBody0Rel().GetTargets()[0]),
                str(j.GetBody1Rel().GetTargets()[0]),
            )
    axes = usd_joint_axes(ARM_USD, to_jig)
    out = {}
    for name in JOINTS:
        b0, b1 = links[name]
        out[name] = (
            union([s for s, b in zip(solids, bodies) if b == b0]),
            union([s for s, b in zip(solids, bodies) if b == b1]),
            union([s for s, b in zip(solids, bodies) if not b.startswith(b1)]),
            union([s for s, b in zip(solids, bodies) if b.startswith(b1)]),
            *axes[name],
        )
    return out, axes


def arm_so100(to_jig, axes_here):
    axes101 = usd_joint_axes(SO101_USD, to_jig)
    so101 = usd_meshes(SO101_USD, to_jig)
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
    q, frame = roll_so100(so100, q, frame_of, hinge, jaw_up)
    _, axes = so100.pose(q)
    chain = [so100.joints[JOINTS[0]]["parent"]] + [
        so100.joints[j]["child"] for j in JOINTS
    ]
    solids = {}
    for link, _, mesh in so100.meshes(q, frame):
        solids.setdefault(link, []).append(solid(mesh))
    out = {}
    for i, name in enumerate(JOINTS):
        point = frame[:3, :3] @ axes[name][0] + frame[:3, 3]
        axis = frame[:3, :3] @ axes[name][1]
        axis *= np.sign(axis @ axes_here[name][1])
        out[name] = (
            union(solids[chain[i]]),
            union(solids[chain[i + 1]]),
            union([s for link in chain[: i + 1] for s in solids.get(link, [])]),
            union([s for link in chain[i + 1 :] for s in solids.get(link, [])]),
            point,
            axis,
        )
    return out


def fmt(a):
    return "    -  " if a is None else f"{a:+7.1f}"


def main():
    to_jig, _ = load_arm()
    here, axes = arm_here(to_jig)
    arms = {"as built here": here, "SO-100": arm_so100(to_jig, axes)}
    failed = []
    print("degrees; hard stop, then anything past the joint, then the table")
    for name in JOINTS:
        print(name)
        for arm, joints in arms.items():
            found = stops(*joints[name])
            print(
                f"  {arm:14s} + {'  '.join(fmt(a) for a in found[1])}   "
                f"- {'  '.join(fmt(a) for a in found[-1])}"
            )
            limit = JOINT_LIMITS_DEG.get(name)
            if limit is None:
                continue
            own_only = name in OWN_STOP_ONLY
            if own_only and arm != "as built here":
                continue
            margin = 0.0 if own_only else MARGIN
            for sign in (1, -1):
                hard = found[sign][0]
                if hard is not None and abs(hard) < limit + margin:
                    failed.append(f"{arm} {name} {sign * limit:+g}")
        if name in JOINT_LIMITS_DEG:
            print(f"  range +-{JOINT_LIMITS_DEG[name]:g}")
    if failed:
        raise SystemExit(
            "a range within its margin of a hard stop: " + ", ".join(failed)
        )
    print("ok")


if __name__ == "__main__":
    main()
