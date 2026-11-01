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

"""A script that puts src/ on its import path runs the project's code in its
own PEP 723 environment, so each package both pin exactly must be at the
same version."""

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
PIN = re.compile(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?==(\S+)$")


def pins(requirements: list[str]) -> dict[str, str]:
    """The exact pins among requirements, by lowercase name."""
    return {
        m.group(1).lower(): m.group(2)
        for m in (PIN.match(r.replace(" ", "")) for r in requirements)
        if m
    }


def header(path: Path) -> dict:
    block = re.search(
        r"^# /// script\n((?:#.*\n)*?)# ///$", path.read_text(), re.MULTILINE
    )
    assert block, f"{path} has no PEP 723 header"
    return tomllib.loads("\n".join(line[2:] for line in block.group(1).splitlines()))


SCRIPTS = sorted(
    p.relative_to(ROOT)
    for p in (ROOT / "scripts").rglob("*.py")
    if re.search(r'sys\.path\.insert\(.*"src"', p.read_text())
)


def test_some_script_puts_src_on_its_path():
    assert SCRIPTS, "no script imports src/; drop this test"


@pytest.mark.parametrize("script", SCRIPTS, ids=str)
def test_script_pins_match_the_project(script):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    ours = pins(project["dependencies"])
    theirs = pins(header(ROOT / script).get("dependencies", []))

    assert {
        name: (theirs[name], ours[name])
        for name in theirs.keys() & ours.keys()
        if theirs[name] != ours[name]
    } == {}
