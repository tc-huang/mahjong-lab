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

"""The v1 modules meant to run without a simulator import none.

Each module is imported in a fresh interpreter, since this one may already
hold what another test imported.
"""

import subprocess
import sys

import pytest

PURE = [
    "mahjong_lab",
    "mahjong_lab.assets",
    "mahjong_lab.faces",
    "mahjong_lab.holds",
    "mahjong_lab.layout",
    "mahjong_lab.lerobot_sim",
    "mahjong_lab.remote",
    "mahjong_lab.remote.client",
    "mahjong_lab.remote.protocol",
    "mahjong_lab.remote.server",
    "mahjong_lab.scripted",
    "mahjong_lab.scripted.intervention",
    "mahjong_lab.scripted.perturbation",
    "mahjong_lab.scripted.planning",
    "mahjong_lab.scripted.trajectory",
    "mahjong_lab.tasks",
    "mahjong_lab.tasks.common",
    "mahjong_lab.tasks.common.registration",
    "mahjong_lab.tasks.common.sampling",
    "mahjong_lab.tasks.common.spec",
    "mahjong_lab.tasks.common.success",
    "mahjong_lab.tasks.rack",
    "mahjong_lab.tasks.rack.instruction",
    "mahjong_lab.tasks.rack.sampling",
    "mahjong_lab.tasks.rack.spec",
    "mahjong_lab.tasks.rack.success",
    "mahjong_lab.tasks.reach",
    "mahjong_lab.tasks.reach.instruction",
    "mahjong_lab.tasks.reach.sampling",
    "mahjong_lab.tasks.reach.spec",
    "mahjong_lab.tasks.reach.success",
    "mahjong_lab.tasks.stand",
    "mahjong_lab.tasks.stand.instruction",
    "mahjong_lab.tasks.stand.sampling",
    "mahjong_lab.tasks.stand.spec",
    "mahjong_lab.tasks.stand.success",
    "mahjong_lab.tasks.tray",
    "mahjong_lab.tasks.tray.instruction",
    "mahjong_lab.tasks.tray.pose",
    "mahjong_lab.tasks.tray.sampling",
    "mahjong_lab.tasks.tray.spec",
    "mahjong_lab.tasks.tray.success",
    "mahjong_lab.tasks.tray.variation",
    "mahjong_lab.scripts.variation_args",
]
FORBIDDEN = ["isaaclab", "isaacsim", "pxr", "newton", "warp", "env.lightbox"]


@pytest.mark.parametrize("module", PURE)
def test_pure_module_imports_no_simulator(module):
    check = (
        "import importlib, sys\n"
        f"importlib.import_module({module!r})\n"
        "print(sorted(m for m in sys.modules\n"
        f"    if any(m == p or m.startswith(p + '.') for p in {FORBIDDEN!r})))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", check], capture_output=True, text=True, check=True
    )

    assert out.stdout.strip() == "[]", out.stdout
