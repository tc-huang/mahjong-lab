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

"""Rebuild and validate all mahjong assets from bundled source artwork offline.

Use an existing isolated Python environment with requirements-mahjong.txt.
Blender, its USD-capable Python, and zstd must already be installed.
"""

import argparse
import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from mahjong_config import REPO, ROOT

SCRIPTS = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--blender", default="blender")
    parser.add_argument(
        "--usd-python",
        required=True,
        help="Python executable with pxr, such as Blender's bundled Python",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    blender = shutil.which(args.blender)
    usd_python = shutil.which(args.usd_python)
    if not blender or not usd_python or not shutil.which("zstd"):
        parser.error(
            "Existing Blender, USD Python and zstd executables are required; nothing is installed automatically"
        )
    packages = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "Pillow", "scipy", "opencv-python", "shapely")
    }
    output.mkdir(parents=True, exist_ok=True)
    for name in ("README.md", "DESIGN.md", "ARTWORK_NOTICE.md"):
        if output != ROOT:
            shutil.copyfile(ROOT / name, output / name)

    def run(command):
        print("RUN:", " ".join(map(str, command)), flush=True)
        subprocess.run(list(map(str, command)), cwd=REPO, check=True)

    def render(script, *options):
        run(
            [
                blender,
                "--background",
                "--factory-startup",
                "--threads",
                "2",
                "--python-exit-code",
                "1",
                "--python",
                SCRIPTS / script,
                "--",
                "--output",
                output,
                *options,
            ]
        )

    with tempfile.TemporaryDirectory(prefix="mahjong-mesh-") as cache:
        run([sys.executable, SCRIPTS / "extract_mahjong_faces.py", "--output", output])
        run(
            [
                sys.executable,
                SCRIPTS / "prepare_mahjong_recess.py",
                "--output",
                output,
                "--mesh-dir",
                cache,
            ]
        )
        render("build_mahjong_set.py", "--mesh-dir", cache)
        render("render_mahjong_gloss.py")
    run([sys.executable, SCRIPTS / "check_mahjong_textures.py", "--output", output])
    for script in (
        "check_mahjong.py",
        "check_mahjong_set.py",
        "check_mahjong_recess.py",
    ):
        run([usd_python, SCRIPTS / script, "--output", output])
    environment = {
        "python": sys.version.split()[0],
        "packages": packages,
        "blender": subprocess.check_output(
            [blender, "--version"], text=True
        ).splitlines()[0],
        "zstd": re.search(
            r"\bv(\d+\.\d+\.\d+)\b",
            subprocess.check_output(["zstd", "--version"], text=True),
        ).group(1),
        "source": "bundled source/Mahjong_eg_TW.jpg.part-{a,b,c}",
        "passed": [
            "42 texture sets",
            "42 watertight recessed meshes",
            "144 rigid-body composition",
            "OpenUSD compliance",
            "G back color",
            "1 MiB per file",
        ],
    }
    (output / "build_environment.json").write_text(
        json.dumps(environment, indent=2) + "\n"
    )
    print(f"PASS: complete offline rebuild and validation at {output}")


if __name__ == "__main__":
    main()
