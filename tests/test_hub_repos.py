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

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
JOBS = ROOT / "cloud/jobs"
sys.path.insert(0, str(JOBS))
spec = importlib.util.spec_from_file_location("hub_repos", JOBS / "hub_repos.py")
assert spec is not None and spec.loader is not None
hub_repos = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hub_repos)

NAME = "mahjong_v1_tray07_twos_physx_vary_off5"
RECORD_ARGS = "--task tray --faces twos --vary --start-offset-deg 5 --episodes 10"


def task(job: str) -> dict:
    return yaml.safe_load((JOBS / f"{job}.yaml").read_text())


class FakeApi:
    def __init__(self, writable: bool = True):
        self.created: list[tuple[str, str, bool]] = []
        self.writable = writable

    def create_repo(self, repo, repo_type, private, exist_ok):
        assert exist_ok
        self.created.append((repo, repo_type, private))

    def auth_check(self, repo, repo_type, write):
        assert write
        if not self.writable:
            raise PermissionError("no write")


def test_a_recording_owner_alone_takes_the_datasets_name():
    envs = {"RECORD_ARGS": RECORD_ARGS, "HUB_DATASET": "tc-huang-mahjong"}
    updates, repos = hub_repos.plan(task("record"), envs)
    assert updates == {"HUB_DATASET": f"tc-huang-mahjong/{NAME}"}
    assert repos == [
        (f"tc-huang-mahjong/{NAME}", "dataset"),
        (f"tc-huang-mahjong/{NAME}_failed", "dataset"),
    ]


def test_a_hub_dataset_of_another_name_stops_the_launch():
    envs = {"RECORD_ARGS": RECORD_ARGS, "HUB_DATASET": "o/other"}
    with pytest.raises(SystemExit):
        hub_repos.plan(task("record"), envs)


def test_a_training_writes_its_model_and_an_evaluation_its_runs():
    assert hub_repos.plan(task("train_act"), {"HUB_REPO": "o/act_x"})[1] == [
        ("o/act_x", "model")
    ]
    envs = {
        "REPO": "u/pi05_x@step-1,u/pi05_y",
        "NAME": "n",
        "N_ACTION_STEPS": "10",
        "RECORD": "1",
        "HUB_OWNER": "o",
    }
    assert hub_repos.plan(task("eval"), envs)[1] == [
        ("o/pi05_x_eval_step-1", "dataset"),
        ("o/pi05_y_eval", "dataset"),
    ]
    assert hub_repos.plan(task("eval"), envs | {"RECORD": "0"})[1] == []
    assert hub_repos.plan(task("test"), {})[1] == []


@pytest.mark.parametrize("private", ["0", "1"])
def test_the_repos_open_before_the_launch(private):
    api = FakeApi()
    updates = hub_repos.prepare(
        task("record"),
        {"RECORD_ARGS": RECORD_ARGS, "HUB_DATASET": "o", "HUB_PRIVATE": private},
        api,
    )
    assert updates == {"HUB_DATASET": f"o/{NAME}"}
    assert api.created == [
        (f"o/{NAME}", "dataset", private == "1"),
        (f"o/{NAME}_failed", "dataset", private == "1"),
    ]


def test_a_token_that_cannot_write_stops_the_launch():
    with pytest.raises(SystemExit):
        hub_repos.open_repos([("o/x", "model")], False, FakeApi(writable=False))


def test_a_dry_launch_opens_nothing():
    api = FakeApi()
    hub_repos.open_repos([("o/x", "model")], False, api, dry=True)
    assert api.created == []


def test_a_dagger_collection_writes_its_run():
    envs = {
        "REPO": "u/pi05_x",
        "REV": "step-1",
        "N_ACTION_STEPS": "5",
        "HUB_OWNER": "o",
    }
    assert hub_repos.plan(task("dagger"), envs)[1] == [
        ("o/pi05_x_dagger_step-1_chunkexec5", "dataset")
    ]
    assert hub_repos.plan(task("dagger"), envs | {"HUB_OWNER": ""})[1] == []


def test_a_resume_repo_opens_private_even_for_a_public_model():
    api = FakeApi()
    envs = {"HUB_REPO": "o/pi05_x", "RESUME_REPO": "o/pi05_x_resume"}
    hub_repos.prepare(task("train_pi05"), envs, api)

    assert api.created == [
        ("o/pi05_x", "model", False),
        ("o/pi05_x_resume", "model", True),
    ]


def test_a_training_without_a_resume_repo_opens_none():
    api = FakeApi()
    hub_repos.prepare(task("train_pi05"), {"HUB_REPO": "o/pi05_x"}, api)

    assert [repo for repo, _, _ in api.created] == ["o/pi05_x"]


def test_an_act_resume_repo_opens_private_too():
    api = FakeApi()
    envs = {"HUB_REPO": "o/act_x", "RESUME_REPO": "o/act_x_resume"}
    hub_repos.prepare(task("train_act"), envs, api)

    assert api.created[-1] == ("o/act_x_resume", "model", True)
