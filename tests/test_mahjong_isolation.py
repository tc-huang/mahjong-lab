"""The v1 modules meant to run without a simulator import none.

Each module is imported in a fresh interpreter, since this one may already
hold what another test imported.
"""

import subprocess
import sys

import pytest

PURE = [
    "env.mahjong",
    "env.mahjong.assets",
    "env.mahjong.faces",
    "env.mahjong.layout",
    "env.mahjong.scripted",
    "env.mahjong.scripted.trajectory",
    "env.mahjong.tasks",
    "env.mahjong.tasks.common",
    "env.mahjong.tasks.common.registry",
    "env.mahjong.tasks.common.sampling",
    "env.mahjong.tasks.common.spec",
    "env.mahjong.tasks.common.success",
    "env.mahjong.tasks.reach",
    "env.mahjong.tasks.reach.instruction",
    "env.mahjong.tasks.reach.sampling",
    "env.mahjong.tasks.reach.spec",
    "env.mahjong.tasks.reach.success",
    "env.mahjong.tasks.stand",
    "env.mahjong.tasks.stand.instruction",
    "env.mahjong.tasks.stand.sampling",
    "env.mahjong.tasks.stand.spec",
    "env.mahjong.tasks.stand.success",
    "env.mahjong.tasks.tray",
    "env.mahjong.tasks.tray.instruction",
    "env.mahjong.tasks.tray.sampling",
    "env.mahjong.tasks.tray.spec",
    "env.mahjong.tasks.tray.success",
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
