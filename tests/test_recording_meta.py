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

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from mahjong_lab import recording_meta as rm

ROOT = Path(__file__).parents[1]
PYTHON = [sys.executable]


def args(**changed) -> argparse.Namespace:
    base = {
        "task": "tray", "faces": "twos", "num_tiles": 7, "episodes": 1000,
        "chunk": 25, "envs": 16, "seed": 0, "physics": "isaacsim_physx",
        "device": "cuda:0", "root": Path("dataset/x"), "out": Path("/tmp/out"),
        "detour": True, "vary": False, "skip_frames": 10,
    }  # fmt: skip
    return argparse.Namespace(**(base | changed))


def dataset(tmp_path: Path, seeds: list[int] | None, ident: dict | None) -> Path:
    """A dataset of one parquet file whose frames drew from seeds, and with
    ident's recording.json if given."""
    (tmp_path / "data/chunk-000").mkdir(parents=True)
    (tmp_path / "meta").mkdir()
    frames: dict[str, list] = {"index": list(range(len(seeds or [0])))}
    if seeds is not None:
        frames["scene.episode"] = [[s, 0, 0] for s in seeds]
    pd.DataFrame(frames).to_parquet(tmp_path / "data/chunk-000/file-000.parquet")
    if ident is not None:
        rm.log_stretch(tmp_path, ident, ROOT, rm.now(), (0, 1), seeds, [], None)
    return tmp_path


def test_the_identity_leaves_out_what_may_differ():
    ident = rm.identity(args(), ROOT)
    assert not rm.VARIABLE & ident["args"].keys()
    assert ident["args"]["skip_frames"] == 10 and ident["args"]["seed"] == 0
    assert rm.identity(args(episodes=2000, device="cpu", root=Path("y")), ROOT) == ident


@pytest.mark.parametrize(
    "changed", [{"chunk": 50}, {"detour": False}, {"skip_frames": 0}]
)
def test_other_arguments_stop_a_resume(tmp_path, changed):
    path = dataset(tmp_path, [0, 1], rm.identity(args(), ROOT))
    with pytest.raises(rm.Mismatch, match=next(iter(changed)).replace("_", "-")):
        rm.check_resume(path, rm.identity(args(**changed), ROOT), 0, 2, PYTHON)


def test_other_data_code_stops_a_resume(tmp_path):
    kept = rm.identity(args(), ROOT) | {"data_code": "0" * 64}
    path = dataset(tmp_path, [0], kept)
    with pytest.raises(rm.Mismatch, match="data_code"):
        rm.check_resume(path, rm.identity(args(), ROOT), 0, 1, PYTHON)


def test_the_same_recording_resumes_from_new_seeds(tmp_path):
    ident = rm.identity(args(), ROOT)
    path = dataset(tmp_path, [0, 0, 1, 3], ident)
    rm.check_resume(path, ident, 0, 4, PYTHON)


@pytest.mark.parametrize("first, next_seed", [(0, 3), (1, 4)])
def test_seeds_already_drawn_from_stop_a_resume(tmp_path, first, next_seed):
    ident = rm.identity(args(seed=first), ROOT)
    path = dataset(tmp_path, [0, 3], ident)
    with pytest.raises(rm.Mismatch, match="seeds"):
        rm.check_resume(path, ident, first, next_seed, PYTHON)


def test_a_dataset_without_its_record_or_seeds_does_not_resume(tmp_path):
    ident = rm.identity(args(), ROOT)
    with pytest.raises(rm.Mismatch, match="recording.json"):
        rm.check_resume(dataset(tmp_path / "a", [0], None), ident, 0, 1, PYTHON)
    with pytest.raises(rm.Mismatch, match="seeds"):
        rm.check_resume(dataset(tmp_path / "b", None, ident), ident, 0, 1, PYTHON)


def test_each_stretch_is_logged_under_the_first_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    ident = rm.identity(args(), ROOT)
    path = dataset(tmp_path, [0], ident)
    monkeypatch.setenv("IMAGE", "ghcr.io/x/isaac-lab:3.0.0")
    gpu = {
        "name": "NVIDIA A40",
        "memory_gb": 44.4,
        "driver": "580.95.05",
        "cuda": "12.8",
    }
    argv = ["--task", "tray", "--episodes", "2", "--physics", "isaacsim_physx"]
    rm.log_stretch(path, {"other": 1}, ROOT, rm.now(), (1, 2), [1], argv, gpu, 3)
    kept = json.loads((path / "meta" / rm.RECORDING).read_text())
    assert kept["identity"] == ident
    assert [s["episodes"] for s in kept["stretches"]] == [[0, 1], [1, 2]]
    assert kept["stretches"][1]["commit"] == "abc123"
    second = kept["stretches"][1]
    assert second["failed"] == 3
    assert second["argv"] == argv
    assert second["environment"]["gpu"] == gpu
    assert second["environment"]["image"] == "ghcr.io/x/isaac-lab:3.0.0"
    assert second["environment"]["lerobot"] == rm.locked(ROOT, "lerobot")


def test_the_data_code_is_the_tracked_files_it_names():
    """data_files, which a host without .git hashes, are what git tracks or
    is to track under DATA_CODE but for what NOT_DATA leaves out: a file
    fetched or built there, which git ignores, is named in NOT_DATA."""
    tracked = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "--", *rm.DATA_CODE],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    kept = {
        Path(p)
        for p in tracked
        if not p.endswith(".md")
        and not rm.NOT_DATA_DIRS & set(Path(p).parts)
        and not any(p.startswith(n) for n in rm.NOT_DATA)
    }
    assert set(rm.data_files(ROOT)) == kept
    assert not any(p.suffix == ".md" for p in kept)


def test_the_environment_says_what_it_cannot_tell(monkeypatch):
    monkeypatch.delenv("IMAGE", raising=False)
    env = rm.environment(ROOT, None)
    assert env["image"] is None and env["gpu"] is None
    assert env["os"] and env["cpu"].endswith(" cores") and env["ram_gb"]
    assert env["lerobot"]
