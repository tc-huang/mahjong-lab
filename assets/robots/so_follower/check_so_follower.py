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
"""Re-derive and check what assets/robots/so_follower/build_so_follower.py assumes.

The build script hard-codes dimensions measured on the upstream meshes. This
measures them again from the fetched files and fails if they drift:

- the mount's tab: the plane of its flat face, its outline and its M3 hole,
  from the boundary loops of that face;
- the fixed jaw's M3 nut pocket, on the SO-100 insert drawn in place of the
  SO-101 jaw, and that the two jaws' STLs share a frame;
- the cradle: its floor, the lens hole and the inner faces of its walls.

Then, on the built so_follower_12v_vinmooog.usda, it checks that the mount and the
webcam do not cut into the fixed jaw, the gripper servo or the moving jaw,
that the webcam only presses into the cradle's tapered walls, and that the
jaw tips show in the bottom half of the webcam's image.

Usage:
    uv run assets/robots/so_follower/build_so_follower.py
    uv run assets/robots/so_follower/check_so_follower.py
"""

import manifold3d as mf
import networkx as nx
import numpy as np
import trimesh
from build_so_follower import (
    CAMERA_MOUNT,
    CRADLE_LENS,
    FOLLOWER,
    FOLLOWER_NUT,
    GRIPPER,
    INSERT,
    INSERT_STL,
    OPTICS,
    OUT_DIR,
    SO101,
    TAB_ALONG,
    TAB_ALONG_RANGE,
    TAB_FACE,
    TAB_HOLE,
    TAB_NORMAL,
    TAB_X_RANGE,
    WEBCAM_BODY,
    WEBCAM_CAMERA,
    load_mount,
)
from pxr import Usd, UsdGeom

TOLERANCE = 0.01  # mm, between a measurement and the build script's constant
CLAMP_LIMIT = 100.0  # mm^3 of webcam pressed into the tapered cradle walls


def loops(tri, facet):
    """The boundary loops of a planar facet, largest first, as vertex arrays."""
    graph = nx.Graph()
    graph.add_edges_from(tri.facets_boundary[facet])
    parts = [tri.vertices[list(c)] for c in nx.connected_components(graph)]
    return sorted(parts, key=len, reverse=True)


def fit_circle(points):
    """Center and radius of a circle through 2D points, least squares."""
    a = np.column_stack([2 * points, np.ones(len(points))])
    (cx, cy, c), *_ = np.linalg.lstsq(a, (points**2).sum(axis=1), rcond=None)
    return np.array([cx, cy]), float(np.sqrt(c + cx * cx + cy * cy))


def facets_where(tri, keep):
    """Indices of facets whose (normal, centroid, area) pass keep, largest first."""
    found = []
    for i, (faces, normal, area) in enumerate(
        zip(tri.facets, tri.facets_normal, tri.facets_area, strict=True)
    ):
        centroid = tri.triangles_center[faces].mean(axis=0)
        if keep(normal, centroid, area):
            found.append((area, i))
    return [i for _, i in sorted(found, reverse=True)]


def measure_tab(tri):
    # The tab lies beyond y = 40 and below z = 25; its biggest flat face is
    # the one that goes against the fixed jaw.
    face = facets_where(tri, lambda n, c, a: c[1] > 40 and c[2] < 25)[0]
    normal = tri.facets_normal[face]
    outline, hole = loops(tri, face)[:2]
    along = np.cross((1.0, 0.0, 0.0), normal)
    plane = float(outline[0] @ normal)
    center, radius = fit_circle(np.column_stack([hole[:, 0], hole @ along]))
    return {
        "normal": normal,
        "along": along,
        "face": plane,
        "x_range": (outline[:, 0].min(), outline[:, 0].max()),
        "along_range": ((outline @ along).min(), (outline @ along).max()),
        "hole": np.array([center[0], 0, 0]) + center[1] * along + plane * normal,
        "hole_radius": radius,
    }


def nut_pockets(tri):
    """Outer face y and the (x, z) centers of the hex nut pockets behind it.

    The face is the biggest facet facing -y; each pocket's floor is a small
    facet facing +y within 5 mm behind it.
    """
    face = facets_where(tri, lambda n, c, a: n[1] < -0.999)[0]
    face_y = float(tri.vertices[tri.faces[tri.facets[face][0]][0]][1])
    floors = facets_where(
        tri,
        lambda n, c, a: n[1] > 0.999 and face_y < c[1] < face_y + 5 and a < 40,
    )
    centers = []
    for i in floors:
        v = tri.vertices[np.unique(tri.faces[tri.facets[i]])]
        centers.append(tuple(float(c) for c in (v.min(0) + v.max(0))[[0, 2]] / 2))
    centers.sort()
    return face_y, centers


def measure_cradle(tri):
    top = facets_where(tri, lambda n, c, a: n[2] > 0.999 and 30 < c[2] < 36)[0]
    floor_z = float(tri.vertices[tri.faces[tri.facets[top][0]][0]][2])
    hole = min(loops(tri, top), key=lambda v: np.ptp(v[:, 0]))
    center, radius = fit_circle(hole[:, :2])
    # Inner wall faces: nearly facing +-y, between the floor and the bolts.
    walls = {}
    for side, (lo, hi) in (("near", (4.0, 10.0)), ("far", (28.0, 35.0))):
        i = facets_where(
            tri,
            lambda n, c, a, lo=lo, hi=hi: (
                abs(n[1]) > 0.99 and lo < c[1] < hi and 36 < c[2] < 58
            ),
        )[0]
        n = tri.facets_normal[i]
        d = float(tri.vertices[tri.faces[tri.facets[i][0]][0]] @ n)
        walls[side] = lambda z, n=n, d=d: (d - n[2] * z) / n[1]
    gap = {z: walls["far"](z) - walls["near"](z) for z in (floor_z, floor_z + 20)}
    return {"floor_z": floor_z, "lens": center, "lens_radius": radius, "gap": gap}


def check_measurements():
    mount = load_mount()
    tab = measure_tab(mount)
    cradle = measure_cradle(mount)
    arm = Usd.Stage.Open(str(SO101))
    follower = UsdGeom.Mesh(arm.GetPrimAtPath(FOLLOWER))
    follower = trimesh.Trimesh(
        np.array(follower.GetPointsAttr().Get()) * 1000,
        np.array(follower.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3),
    )
    so101_y, so101_nuts = nut_pockets(follower)
    insert = trimesh.load(INSERT_STL)
    so100_y, so100_nuts = nut_pockets(insert)

    print(
        f"tab: normal {np.round(tab['normal'], 4)}, face at {tab['face']:.3f}, "
        f"x {np.round(tab['x_range'], 3)}, along {np.round(tab['along_range'], 3)}, "
        f"hole {np.round(tab['hole'], 3)} r {tab['hole_radius']:.2f}"
    )
    print(
        f"cradle: floor top z {cradle['floor_z']:.2f}, lens hole "
        f"{np.round(cradle['lens'], 3)} r {cradle['lens_radius']:.2f}, wall gap "
        + ", ".join(f"{g:.2f} at z {z:.0f}" for z, g in cradle["gap"].items())
    )
    print(
        f"SO-101 fixed jaw: face y {so101_y:.2f}, nut pockets (x, z) {np.round(so101_nuts, 3).tolist()}"
    )
    print(
        f"SO-100 insert:    face y {so100_y:.2f}, nut pockets (x, z) {np.round(so100_nuts, 3).tolist()}"
    )

    close = lambda a, b: np.allclose(a, b, atol=TOLERANCE)
    assert close(tab["normal"], TAB_NORMAL), "tab normal"
    assert close(tab["along"], TAB_ALONG), "tab direction"
    assert close(tab["face"], TAB_FACE), "tab face plane"
    assert close(tab["x_range"], TAB_X_RANGE), "tab width"
    assert close(tab["along_range"], TAB_ALONG_RANGE), "tab length"
    assert close(tab["hole"], TAB_HOLE), "tab hole"
    assert close(cradle["lens"], CRADLE_LENS[:2]), "lens hole center"
    assert close(cradle["floor_z"], CRADLE_LENS[2]), "cradle floor"
    height = WEBCAM_BODY[1]
    low, high = cradle["gap"].values()
    assert low > height > high, f"walls do not clamp a {height} mm body"
    # The insert is drawn in the SO-101 jaw's frame: their x spans and their
    # fingertips' reach match.
    assert close(insert.bounds[:, 0], follower.bounds[:, 0]), "jaw frames, x"
    assert close(insert.bounds[1, 2], follower.bounds[1, 2]), "jaw frames, tip"
    assert len(so100_nuts) == 1, "nut pocket count"
    assert close(so100_y, FOLLOWER_NUT[1]), "insert face"
    assert close(so100_nuts[0], FOLLOWER_NUT[[0, 2]]), "FOLLOWER_NUT is not its pocket"


def gripper_meshes(stage):
    """Named trimeshes in the gripper frame, millimeters, holes filled."""
    to_gripper = np.linalg.inv(
        np.array(
            UsdGeom.Xformable(
                stage.GetPrimAtPath(GRIPPER)
            ).ComputeLocalToWorldTransform(0)
        ).T
    )
    paths = {
        "fixed jaw": f"{INSERT}/Mesh",
        "gripper servo": f"{GRIPPER}/sts3215_03a_v1",
        "moving jaw": f"{GRIPPER}/moving_jaw_so101_v1/moving_jaw_so101_v1",
        "mount": f"{CAMERA_MOUNT}/webcam_mount/Mesh",
        "webcam": f"{CAMERA_MOUNT}/webcam/Body",
        "bezel": f"{CAMERA_MOUNT}/webcam/Bezel",
    }
    meshes = {}
    for name, path in paths.items():
        prim = stage.GetPrimAtPath(path)
        mesh = UsdGeom.Mesh(prim)
        world = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T
        tri = trimesh.Trimesh(
            np.array(mesh.GetPointsAttr().Get()),
            np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3),
        )
        tri.apply_transform(to_gripper @ world)
        tri.apply_scale(1000.0)
        tri.merge_vertices()
        trimesh.repair.fill_holes(tri)
        meshes[name] = mf.Manifold(
            mf.Mesh(tri.vertices.astype(np.float32), tri.faces.astype(np.uint32))
        )
    return meshes


def check_fit():
    stage = Usd.Stage.Open(str(OUT_DIR / "so_follower_12v_vinmooog.usda"))
    meshes = gripper_meshes(stage)
    limits = {
        (a, b): 0.0
        for a in ("mount", "webcam", "bezel")
        for b in ("fixed jaw", "gripper servo", "moving jaw")
    }
    limits[("webcam", "mount")] = CLAMP_LIMIT
    limits[("bezel", "mount")] = 0.0
    for (a, b), limit in limits.items():
        overlap = (meshes[a] ^ meshes[b]).volume()
        print(f"{a} into {b}: {overlap:.1f} mm^3 (limit {limit:.0f})")
        assert overlap <= limit + 0.5, f"{a} cuts into {b}"

    # The jaw tips, in the webcam's camera frame: in view, below center.
    to_camera = np.linalg.inv(
        np.array(
            UsdGeom.Xformable(stage.GetPrimAtPath(OPTICS)).ComputeLocalToWorldTransform(
                0
            )
        ).T
    )
    focal = WEBCAM_CAMERA["focal_length"]
    half_width = WEBCAM_CAMERA["horizontal_aperture"] / 2
    half_height = half_width * 3 / 4
    for path in (
        f"{GRIPPER}/fixed_jaw_sph_tip1",
        f"{GRIPPER}/moving_jaw_so101_v1/moving_jaw_sph_tip1",
    ):
        world = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        tip = np.array(world.ComputeLocalToWorldTransform(0)).T[:, 3]
        x, y, z, _ = to_camera @ tip
        u, v = focal * x / -z, focal * y / -z
        print(f"{path.rsplit('/', 1)[1]} at ({u:+.2f}, {v:+.2f}) mm on the sensor")
        assert z < 0 and abs(u) < half_width and -half_height < v < 0, (
            f"{path} is not in the bottom half of the webcam's image"
        )


def main():
    check_measurements()
    check_fit()
    print("PASS")


if __name__ == "__main__":
    main()
