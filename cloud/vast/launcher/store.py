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

"""An instance's state, kept on this machine in outputs/vast/<name>.json so
that later commands can find it. The state holds its own name, so whatever
has the state knows where it and its logs go."""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "outputs/vast"


def save(state: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{state['name']}.json").write_text(json.dumps(state, indent=2))


def load(name: str) -> dict:
    path = OUT / f"{name}.json"
    if not path.exists():
        sys.exit(f"no instance named {name}: {path} does not exist")
    return {**json.loads(path.read_text()), "name": name}
