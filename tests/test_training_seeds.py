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

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from data.training_seeds import held_seeds

ROOT = Path(__file__).parents[1]


def dataset(root: Path, rows: list | None) -> Path:
    (root / "data/chunk-000").mkdir(parents=True)
    frames = pd.DataFrame({"index": list(range(len(rows or [0])))})
    if rows is not None:
        frames["scene.episode"] = rows
    frames.to_parquet(root / "data/chunk-000/file-000.parquet")
    return root


def test_the_seeds_are_the_episodes_own(tmp_path):
    root = dataset(tmp_path, [[3, 0, 0], [3, 1, 0], [0, 0, 1]])
    assert held_seeds(root) == [0, 3]
    assert held_seeds(dataset(tmp_path / "old", None)) is None


def test_the_file_names_the_dataset_and_its_seeds(tmp_path):
    root = dataset(tmp_path / "d", [[2000000, 0, 0]])
    out = tmp_path / "training_seeds.json"
    subprocess.run(
        [sys.executable, str(ROOT / "src/data/training_seeds.py"), str(root), "u/d",
         "--out", str(out)],
        check=True, capture_output=True,
    )  # fmt: skip
    assert json.loads(out.read_text()) == {"dataset": "u/d", "seeds": [2000000]}
