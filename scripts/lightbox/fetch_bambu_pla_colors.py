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
# requires-python = ">=3.13"
# dependencies = []
# ///
"""Fetch Bambu Lab PLA filament colors into outputs/filament/bambu_pla_colors.json,
a table to look a print's color up in when choosing a material's render color.

The source table ships with Bambu Studio, which is AGPL-3.0, so the output is
fetched on demand into outputs/, which git and SkyPilot leave alone, rather
than committed. The download is pinned
to one commit and checked against its git blob SHA-1.

Usage:
    uv run scripts/lightbox/fetch_bambu_pla_colors.py
"""

import hashlib
import json
import urllib.request
from pathlib import Path

REPO = "bambulab/BambuStudio"
COMMIT = "804d93bb5de142c48c0dabedba87736ea9553206"
PATH = "resources/profiles/BBL/filament/filaments_color_codes.json"
BLOB_SHA1 = "f236cab20b1f2c59058a374c13b5f007c18b3920"
OUT = Path(__file__).resolve().parents[2] / "outputs/filament/bambu_pla_colors.json"
KINDS = {"单色": "single", "渐变色": "gradient", "多拼色": "multicolor"}


def main():
    url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{PATH}"
    req = urllib.request.Request(url, headers={"User-Agent": "fetch_bambu_pla_colors"})
    with urllib.request.urlopen(req) as r:
        data = r.read()
    sha1 = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    if sha1 != BLOB_SHA1:
        raise SystemExit(f"Blob SHA-1 mismatch: expected {BLOB_SHA1}, got {sha1}")
    colors = [
        {
            "code": row["fila_color_code"],
            "type": row["fila_type"],
            "name": row["fila_color_name"]["en"],
            "name_zh": row["fila_color_name"]["zh"],
            "kind": KINDS[row["fila_color_type"]],
            # sRGB with alpha, "#RRGGBBAA"; gradient and multicolor list several.
            "hex": row["fila_color"],
        }
        for row in json.loads(data)["data"]
        if row["fila_type"].startswith("PLA")
    ]
    colors.sort(key=lambda c: (c["type"], c["code"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "source": {
                    "repo": REPO,
                    "commit": COMMIT,
                    "path": PATH,
                    "license": "AGPL-3.0",
                },
                "colors": colors,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    types = sorted({c["type"] for c in colors})
    print(f"Wrote {len(colors)} colors across {len(types)} PLA types to {OUT}")


if __name__ == "__main__":
    main()
