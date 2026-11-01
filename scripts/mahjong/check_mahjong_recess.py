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

"""Validate all 42 watertight recesses and unchanged outer-envelope collisions."""

import argparse
import json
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
    args = parser.parse_args()
    root = args.output
    base = Usd.Stage.Open(str(root / "red_zhong.usdc"))
    collider = base.GetPrimAtPath("/Mahjong/Collision")
    tiles = [
        tile["id"] for tile in json.loads((root / "manifest.json").read_text())["tiles"]
    ]
    for tile in tiles:
        path = str(root / "tiles" / f"{tile}.usda")
        stage = Usd.Stage.Open(path)
        assert stage.GetDefaultPrim().HasAPI(UsdPhysics.RigidBodyAPI)
        assert math.isclose(
            UsdPhysics.MassAPI(stage.GetDefaultPrim()).GetMassAttr().Get(),
            0.020,
            abs_tol=1e-8,
        )
        assert UsdGeom.GetStageMetersPerUnit(stage) == 1
        assert UsdGeom.GetStageUpAxis(stage) == "Z"
        collision = stage.GetPrimAtPath("/Mahjong/Collision")
        for attribute in (
            "points",
            "faceVertexCounts",
            "faceVertexIndices",
            "physics:approximation",
        ):
            assert (
                collision.GetAttribute(attribute).Get()
                == collider.GetAttribute(attribute).Get()
            )
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Mahjong/Visual"))
        points = mesh.GetPointsAttr().Get()
        for axis, dimension in enumerate((0.022, 0.029, 0.017)):
            assert math.isclose(
                max(p[axis] for p in points) - min(p[axis] for p in points),
                dimension,
                abs_tol=1e-8,
            )
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        edges, cursor, faces = Counter(), 0, []
        for count in counts:
            face = list(indices[cursor : cursor + count])
            faces.append(face)
            cursor += count
            for a, b in zip(face, face[1:] + face[:1]):
                edges[a, b] += 1
        assert all(value == 1 and edges[b, a] == 1 for (a, b), value in edges.items())
        subsets = UsdShade.MaterialBindingAPI(mesh).GetMaterialBindSubsets()
        assigned = [i for subset in subsets for i in subset.GetIndicesAttr().Get()]
        assert sorted(assigned) == list(range(len(counts)))
        patch = (
            stage.GetPrimAtPath("/Mahjong/Visual/Material2")
            .GetAttribute("indices")
            .Get()
        )
        heights = [points[i][2] for face_id in patch for i in faces[face_id]]
        assert math.isclose(max(heights), 0.0085, abs_tol=1e-8)
        assert math.isclose(min(heights), 0.00825, abs_tol=1e-8)
        assert any(0.00826 < height < 0.00849 for height in heights)
        _, _, missing = UsdUtils.ComputeAllDependencies(path)
        assert not missing, missing
        checker = UsdUtils.ComplianceChecker()
        checker.CheckCompliance(path)
        assert not checker.GetErrors(), checker.GetErrors()
        assert not checker.GetFailedChecks(), checker.GetFailedChecks()
        print(
            f"PASS: {tile}, 0.25 mm actual recess with sloped walls, closed surface, unchanged collider, USD compliant"
        )


if __name__ == "__main__":
    main()
