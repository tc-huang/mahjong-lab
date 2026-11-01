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

"""Compare artwork and mesh data between two builds, independent of USD IDs."""

import argparse
import hashlib
import json
from pathlib import Path

from pxr import Usd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--rebuilt", type=Path, required=True)
    args = parser.parse_args()
    original = json.loads((args.reference / "manifest.json").read_text())
    rebuilt = json.loads((args.rebuilt / "manifest.json").read_text())
    assert [(t["id"], t["count"]) for t in original["tiles"]] == [
        (t["id"], t["count"]) for t in rebuilt["tiles"]
    ]
    for tile in original["tiles"]:
        for field in ("texture", "roughness_texture", "ink_mask"):
            assert (
                hashlib.sha256((args.reference / tile[field]).read_bytes()).digest()
                == hashlib.sha256((args.rebuilt / tile[field]).read_bytes()).digest()
            ), (tile["id"], field)
        left = Usd.Stage.Open(str(args.reference / tile["usd"]))
        right = Usd.Stage.Open(str(args.rebuilt / tile["usd"]))
        for name in ("Visual", "Collision"):
            for attr in (
                "points",
                "faceVertexCounts",
                "faceVertexIndices",
                "normals",
                "primvars:st",
            ):
                path = f"/Mahjong/{name}"
                assert (
                    left.GetPrimAtPath(path).GetAttribute(attr).Get()
                    == right.GetPrimAtPath(path).GetAttribute(attr).Get()
                ), (tile["id"], name, attr)
        for index in range(3):
            path = f"/Mahjong/Visual/Material{index}"
            assert (
                left.GetPrimAtPath(path).GetAttribute("indices").Get()
                == right.GetPrimAtPath(path).GetAttribute("indices").Get()
            )
    print(
        "PASS: 42 faces have identical texture bytes, geometry, normals, UVs, colliders and material partitions"
    )
    print(
        "Back color is deliberately excluded; check_mahjong_set.py validates the selected G color"
    )


if __name__ == "__main__":
    main()
