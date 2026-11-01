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

"""Check inventory, per-tile texture references and all USD compositions."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from pxr import Usd, UsdPhysics, UsdUtils


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "assets/objects/mahjong",
    )
    root = parser.parse_args().output
    manifest = json.loads((root / "manifest.json").read_text())
    tiles = manifest["tiles"]
    assert len(tiles) == 42
    assert len({t["id"] for t in tiles}) == 42
    expected = {t["id"]: t["count"] for t in tiles}
    assert Counter(expected.values()) == {4: 34, 1: 8}
    assert len({t["sha256"] for t in tiles}) == 42
    assert {t["label"]: t["number"] for t in tiles if t["suit"] == "flower"} == {
        "梅": 1,
        "蘭": 2,
        "菊": 3,
        "竹": 4,
    }
    metadata = json.loads((root / "metadata.json").read_text())
    assert metadata["dimensions_mm_xyz"] == [22, 29, 17]
    assert metadata["back_srgb"] == manifest["back_srgb"] == "#6A8F50"
    assert metadata["face_srgb"] == manifest["face_srgb"] == "#F3F3F1"
    assert manifest["artwork_license"] == "CC-BY-SA-4.0"
    assert (root / manifest["artwork_notice"]).is_file()
    for tile in tiles:
        assert (
            hashlib.sha256((root / tile["texture"]).read_bytes()).hexdigest()
            == tile["sha256"]
        )
        path = str(root / tile["usd"])
        stage = Usd.Stage.Open(path)
        back = (
            stage.GetPrimAtPath("/Mahjong/Looks/Green/Surface")
            .GetAttribute("inputs:diffuseColor")
            .Get()
        )
        expected_back = [int("6A8F50"[i : i + 2], 16) / 255 for i in (0, 2, 4)]
        expected_back = [
            c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
            for c in expected_back
        ]
        assert all(
            math.isclose(a, b, abs_tol=1e-7) for a, b in zip(back, expected_back)
        )
        assert stage.GetDefaultPrim().GetCustomDataByKey("recessDepthMeters") == 0.00025
        attr = stage.GetPrimAtPath("/Mahjong/Looks/Face/Texture").GetAttribute(
            "inputs:file"
        )
        assert (
            Path(attr.Get().resolvedPath).resolve()
            == (root / tile["texture"]).resolve()
        )
        assert stage.GetDefaultPrim().HasAPI(UsdPhysics.RigidBodyAPI)
        roughness = (
            stage.GetPrimAtPath("/Mahjong/Looks/Face/Roughness")
            .GetAttribute("inputs:file")
            .Get()
        )
        assert (
            Path(roughness.resolvedPath).resolve()
            == (root / tile["roughness_texture"]).resolve()
        )
        for field in ("roughness_texture", "ink_mask"):
            assert (
                hashlib.sha256((root / tile[field]).read_bytes()).hexdigest()
                == tile[field + "_sha256"]
            )
        checker = UsdUtils.ComplianceChecker()
        checker.CheckCompliance(path)
        assert not checker.GetErrors(), (tile["id"], checker.GetErrors())
        assert not checker.GetFailedChecks(), (tile["id"], checker.GetFailedChecks())
    for name, count in (("mahjong_42.usda", 42), ("mahjong_144.usda", 144)):
        stage = Usd.Stage.Open(str(root / name))
        bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        assert len(bodies) == count
        actual = Counter(p.GetCustomDataByKey("tileId") for p in bodies)
        assert actual == (expected if count == 144 else {key: 1 for key in expected})
        _, _, missing = UsdUtils.ComputeAllDependencies(str(root / name))
        assert not missing, missing
        print(
            f"PASS: {name}, {count} rigid bodies, correct multiplicities, no missing dependencies"
        )
    assert (root / "textures/red_zhong.png").read_bytes() == (
        root / "textures/dragon_red.png"
    ).read_bytes()
    assert (root / "roughness/red_zhong.png").read_bytes() == (
        root / "roughness/dragon_red.png"
    ).read_bytes()
    print("PASS: all 42 unique textures and USD material bindings; OpenUSD compliance")
    assert all(
        path.stat().st_size <= 1024 * 1024 for path in root.rglob("*") if path.is_file()
    )
    print(
        "PASS: all asset files fit the repository 1 MiB limit; green backs and recess depths match"
    )


if __name__ == "__main__":
    main()
