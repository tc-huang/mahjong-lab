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

"""Validate the generated asset using OpenUSD, without starting Isaac Sim."""

import argparse
import math
from collections import Counter
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "assets/objects/mahjong",
    )
    asset = parser.parse_args().output / "red_zhong.usdc"
    stage = Usd.Stage.Open(str(asset))
    root = stage.GetDefaultPrim()
    assert str(root.GetPath()) == "/Mahjong"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert root.HasAPI(UsdPhysics.RigidBodyAPI)
    assert math.isclose(
        UsdPhysics.MassAPI(root).GetMassAttr().Get(), 0.020, abs_tol=1e-8
    )
    for name in ("Visual", "Collision"):
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/Mahjong/{name}"))
        points = mesh.GetPointsAttr().Get()
        for axis, expected in enumerate((0.022, 0.029, 0.017)):
            low = min(p[axis] for p in points)
            high = max(p[axis] for p in points)
            assert math.isclose(high - low, expected, abs_tol=1e-8)
            assert math.isclose(high, -low, abs_tol=1e-8)
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        assert sum(counts) == len(indices)
        edges = Counter()
        cursor = 0
        volume = 0.0
        for count in counts:
            face = list(indices[cursor : cursor + count])
            cursor += count
            for a, b in zip(face, face[1:] + face[:1]):
                edges[(a, b)] += 1
            a = points[face[0]]
            for i in range(1, len(face) - 1):
                b, c = points[face[i]], points[face[i + 1]]
                volume += a * (b ^ c) / 6
        assert all(n == 1 and edges[b, a] == 1 for (a, b), n in edges.items())
        assert 0 < volume < 0.022 * 0.029 * 0.017
        print(
            f"{name}: closed outward-facing mesh, {len(points)} vertices, {volume * 1e9:.1f} mm^3"
        )
    visual = UsdGeom.Mesh(stage.GetPrimAtPath("/Mahjong/Visual"))
    subsets = UsdShade.MaterialBindingAPI(visual).GetMaterialBindSubsets()
    assigned = [i for subset in subsets for i in subset.GetIndicesAttr().Get()]
    assert sorted(assigned) == list(range(len(visual.GetFaceVertexCountsAttr().Get())))
    points = visual.GetPointsAttr().Get()
    indices = visual.GetFaceVertexIndicesAttr().Get()
    counts = visual.GetFaceVertexCountsAttr().Get()
    faces = []
    cursor = 0
    for count in counts:
        faces.append(indices[cursor : cursor + count])
        cursor += count
    for subset in subsets:
        mat, _ = UsdShade.MaterialBindingAPI(subset).ComputeBoundMaterial()
        name = mat.GetPrim().GetName()
        for face in subset.GetIndicesAttr().Get():
            zs = [points[i][2] for i in faces[face]]
            if name == "Green":
                assert max(zs) <= 0.0035 + 1e-8
            else:
                assert min(zs) >= 0.0035 - 1e-8
            if name == "Face":
                assert all(0.00825 - 1e-8 <= z <= 0.0085 + 1e-8 for z in zs)
    collision = stage.GetPrimAtPath("/Mahjong/Collision")
    assert UsdPhysics.CollisionAPI(collision).GetCollisionEnabledAttr().Get()
    assert (
        UsdPhysics.MeshCollisionAPI(collision).GetApproximationAttr().Get()
        == "convexHull"
    )
    assert (
        "PhysxCollisionAPI"
        in collision.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
    )
    _, textures, missing = UsdUtils.ComputeAllDependencies(str(asset))
    assert not missing, missing
    assert len(textures) == 4 and all(Path(path).is_file() for path in textures)
    assert {Path(path).parent.name for path in textures} == {"textures", "roughness"}
    surface = UsdShade.Shader(stage.GetPrimAtPath("/Mahjong/Looks/Face/Surface"))
    roughness_source, output, _ = surface.GetInput("roughness").GetConnectedSource()
    assert str(roughness_source.GetPrim().GetPath()) == "/Mahjong/Looks/Face/Roughness"
    assert output == "r"
    roughness = UsdShade.Shader(roughness_source.GetPrim())
    assert roughness.GetInput("sourceColorSpace").Get() == "raw"
    assert surface.GetInput("metallic").Get() == 0
    print(
        "PASS: meter units, dimensions, layers, recessed face, materials, physics, texture dependencies"
    )


if __name__ == "__main__":
    main()
