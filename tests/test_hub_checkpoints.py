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
import os
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

# A script run from cloud/jobs/, not a package module: load it from its path.
_SPEC = importlib.util.spec_from_file_location(
    "hub_checkpoints", Path(__file__).parents[1] / "cloud/jobs/hub_checkpoints.py"
)
assert _SPEC is not None and _SPEC.loader is not None
hub_checkpoints = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hub_checkpoints)

TRAINER = """
import os, sys, time
from pathlib import Path
ckpts, code = Path(sys.argv[1]), int(sys.argv[2])
for step in ("000100", "000200"):
    (ckpts / step / "pretrained_model").mkdir(parents=True)
    (ckpts / step / "pretrained_model" / "config.json").write_text("{}")
    (ckpts / "last").unlink(missing_ok=True)
    os.symlink(step, ckpts / "last")
    time.sleep(0.3)
sys.exit(code)
"""
"""Saves two checkpoints as lerobot does, linking last to each once saved,
then exits with its second argument."""


class FakeApi:
    def __init__(self, failures: int = 0):
        self.calls: list[tuple[str, str]] = []
        self.held: list[str] = []
        self.deleted: list[str] = []
        self.squashed = 0
        self.failures = failures

    def create_repo(self, repo, private, exist_ok):
        self.private = private
        self.repos = [*getattr(self, "repos", []), (repo, private)]

    def create_branch(self, repo, branch, exist_ok):
        pass

    def list_repo_tree(self, repo, path_in_repo):
        return [SimpleNamespace(path=path) for path in self.held]

    def delete_folder(self, path, repo_id):
        self.held.remove(path)
        self.deleted.append(path)

    def super_squash_history(self, repo):
        self.squashed += 1

    def upload_folder(
        self, repo_id, folder_path, commit_message, revision=None, path_in_repo=None,
        ignore_patterns=None,
    ):  # fmt: skip
        if self.failures:
            self.failures -= 1
            raise ConnectionError("the Hub went away")
        if path_in_repo and path_in_repo.startswith("checkpoints/"):
            self.calls.append((repo_id, path_in_repo))
            self.held.append(path_in_repo)
            self.ignored = ignore_patterns
            return
        self.calls.append(("folder", revision))

    def upload_file(
        self, path_or_fileobj, path_in_repo, repo_id, revision, commit_message
    ):
        self.calls.append((path_in_repo, revision))


def train(tmp_path, api, code=0, card=None, notice=None, resume="", every=0.05):
    ckpts = tmp_path / "checkpoints"
    ckpts.mkdir()
    hub = hub_checkpoints.Hub(
        "user/model", private=True, notice=notice, api=api, resume_repo=resume
    )
    command = [sys.executable, "-c", TRAINER, str(ckpts), str(code)]
    return hub_checkpoints.run(command, ckpts, "job", hub, card=card, every=every), ckpts


def test_pushes_each_checkpoint_once_as_it_trains_and_the_last_to_main(tmp_path):
    api = FakeApi()
    code, ckpts = train(tmp_path, api)

    assert code == 0
    folders = [rev for kind, rev in api.calls if kind == "folder"]
    assert folders == ["step-000100", "step-000200", "main"]
    assert (ckpts / "000100" / hub_checkpoints.PUSHED).exists()


def test_the_card_goes_first_and_the_notice_with_every_push(tmp_path):
    card, notice = tmp_path / "README.md", tmp_path / "NOTICE"
    card.write_text("card")
    notice.write_text("terms")
    api = FakeApi()
    train(tmp_path, api, card=card, notice=notice)

    assert api.calls[:2] == [("README.md", "main"), ("NOTICE", "main")]
    assert api.calls.count(("NOTICE", "step-000100")) == 1


def test_a_failed_push_is_tried_again(tmp_path):
    api = FakeApi(failures=1)
    code, _ = train(tmp_path, api)

    assert code == 0
    folders = [rev for kind, rev in api.calls if kind == "folder"]
    assert folders == ["step-000100", "step-000200", "main"]


def test_a_failed_training_keeps_its_code_and_what_it_saved(tmp_path):
    api = FakeApi()
    code, _ = train(tmp_path, api, code=3)

    assert code == 3
    assert ("folder", "step-000200") in api.calls


def test_a_failed_training_leaves_main_as_it_was(tmp_path):
    api = FakeApi()
    code, _ = train(tmp_path, api, code=3)

    assert code == 3
    folders = [rev for kind, rev in api.calls if kind == "folder"]
    assert folders == ["step-000100", "step-000200"]


def test_a_step_not_yet_linked_by_last_is_still_being_saved(tmp_path):
    for step in ("000100", "000200"):
        (tmp_path / step).mkdir()
    os.symlink("000100", tmp_path / "last")

    assert [p.name for p in hub_checkpoints.ready(tmp_path)] == ["000100"]


def test_without_a_repo_the_command_runs_and_nothing_is_pushed(tmp_path):
    command = [sys.executable, "-c", "raise SystemExit(5)"]
    assert hub_checkpoints.run(command, tmp_path, "job", None, every=0.05) == 5


def test_each_push_names_the_codes_commit(tmp_path, monkeypatch):
    messages = []

    class Recording(FakeApi):
        def upload_folder(self, repo_id, folder_path, revision, commit_message):
            messages.append(commit_message)

    monkeypatch.setenv("GIT_COMMIT", "abc123")
    hub = hub_checkpoints.Hub("user/model", private=True, notice=None, api=Recording())
    hub.push(tmp_path, "step-000100", "job step 000100")
    assert messages == ["job step 000100 (code abc123)"]


def test_each_checkpoint_carries_the_attached_files(tmp_path):
    seeds = tmp_path / "training_seeds.json"
    seeds.write_text("{}")
    api = FakeApi()
    hub = hub_checkpoints.Hub(
        "user/model", private=True, notice=None, api=api, attach=(seeds,)
    )
    hub.push(tmp_path, "step-000100", "job step 000100")
    card = tmp_path / "card.md"
    card.write_text("card")
    hub.push(card, "main", "card")
    assert api.calls == [
        ("folder", "step-000100"),
        ("training_seeds.json", "step-000100"),
        ("README.md", "main"),
    ]


def test_each_checkpoint_carries_a_consistent_trackio_snapshot(tmp_path):
    logs = tmp_path / "trackio"
    logs.mkdir()
    db = sqlite3.connect(logs / "lerobot.db")
    db.execute("pragma journal_mode=WAL")
    db.execute("create table metrics (value integer)")
    db.execute("insert into metrics values (7)")
    db.commit()
    calls = []

    class Logging(FakeApi):
        def upload_folder(
            self, repo_id, folder_path, revision, commit_message, path_in_repo=None
        ):
            if path_in_repo == "trackio":
                with sqlite3.connect(Path(folder_path) / "lerobot.db") as db:
                    calls.append(
                        (
                            db.execute("select value from metrics").fetchone()[0],
                            path_in_repo,
                            revision,
                        )
                    )
            else:
                calls.append((str(folder_path), path_in_repo, revision))

    hub = hub_checkpoints.Hub(
        "user/model", private=True, notice=None, api=Logging(), logs=logs
    )
    try:
        hub.push(tmp_path, "step-000100", "job step 000100")
    finally:
        db.close()
    assert calls == [
        (str(tmp_path), None, "step-000100"),
        (7, "trackio", "step-000100"),
    ]


def test_the_command_runs_where_and_with_what_it_is_told(tmp_path):
    script = "import os; open('seen', 'w').write(os.environ['SEEN'])"
    code = hub_checkpoints.run(
        [sys.executable, "-c", script],
        tmp_path,
        "job",
        None,
        every=0.05,
        cwd=tmp_path,
        env={"SEEN": "yes"},
    )
    assert code == 0 and (tmp_path / "seen").read_text() == "yes"


def stepped(tmp_path, *steps):
    for step in steps:
        (tmp_path / step / "pretrained_model").mkdir(parents=True)
    os.symlink(steps[-1], tmp_path / "last")


def test_a_resume_repo_follows_the_model_and_holds_only_the_newest_checkpoint(tmp_path):
    api = FakeApi()
    stepped(tmp_path, "000100", "000200")
    hub = hub_checkpoints.Hub(
        "user/model", private=False, notice=None, api=api, resume_repo="user/resume"
    )
    api.held = ["checkpoints/000050"]
    hub_checkpoints.push_state(hub, tmp_path, "job")
    hub_checkpoints.push_state(hub, tmp_path, "job")

    assert ("user/resume", False) in api.repos
    assert api.calls == [("user/resume", "checkpoints/000200")]
    assert api.held == ["checkpoints/000200"] and api.squashed == 1
    assert set(api.ignored) == {hub_checkpoints.PUSHED, hub_checkpoints.RESUMED}
    assert (tmp_path / "000100" / hub_checkpoints.RESUMED).exists()


def test_a_failed_whole_push_is_tried_again_and_fails_nothing(tmp_path):
    api = FakeApi()
    stepped(tmp_path, "000200")
    hub = hub_checkpoints.Hub(
        "user/model", private=True, notice=None, api=api, resume_repo="user/resume"
    )
    api.failures = 1
    hub_checkpoints.push_state(hub, tmp_path, "job")
    assert not (tmp_path / "000200" / hub_checkpoints.RESUMED).exists()
    hub_checkpoints.push_state(hub, tmp_path, "job")
    assert api.calls == [("user/resume", "checkpoints/000200")]


def test_a_failed_training_keeps_its_last_checkpoint_resumable(tmp_path):
    api = FakeApi()
    code, ckpts = train(tmp_path, api, code=3, resume="user/resume")
    assert code == 3
    assert api.held == ["checkpoints/000200"]
    assert (ckpts / "000200" / hub_checkpoints.RESUMED).exists()


def test_a_finished_training_keeps_its_last_checkpoint_resumable(tmp_path):
    api = FakeApi()
    # The trainer ends during the first wait, so only the end can push.
    code, ckpts = train(tmp_path, api, resume="user/resume", every=2.0)
    assert code == 0
    assert api.held == ["checkpoints/000200"]
    assert (ckpts / "000200" / hub_checkpoints.RESUMED).exists()


def test_stops_only_after_model_and_training_state_are_uploaded(tmp_path):
    ckpts = tmp_path / "checkpoints"
    ckpts.mkdir()
    script = """
import os, sys, time
from pathlib import Path
ckpts = Path(sys.argv[1])
for step in ("000100", "000200"):
    (ckpts / step / "pretrained_model").mkdir(parents=True)
    (ckpts / "last").unlink(missing_ok=True)
    os.symlink(step, ckpts / "last")
    time.sleep(2)
"""
    api = FakeApi()
    hub = hub_checkpoints.Hub(
        "user/model", private=True, notice=None, api=api, resume_repo="user/resume"
    )
    code = hub_checkpoints.run(
        [sys.executable, "-c", script, str(ckpts)],
        ckpts,
        "job",
        hub,
        every=0.05,
        stop_after_checkpoint=100,
    )

    assert code == 0
    assert not (ckpts / "000200").exists()
    assert (ckpts / "000100" / hub_checkpoints.PUSHED).exists()
    assert (ckpts / "000100" / hub_checkpoints.RESUMED).exists()
    assert api.held == ["checkpoints/000100"]
    assert ("folder", "main") in api.calls


def test_without_a_resume_repo_no_checkpoint_goes_whole(tmp_path):
    api = FakeApi()
    train(tmp_path, api)
    assert not any(str(path).startswith("checkpoints/") for _, path in api.calls)


def test_a_resume_repo_carries_the_notice(tmp_path):
    api = FakeApi()
    stepped(tmp_path, "000200")
    notice = tmp_path / "NOTICE"
    notice.write_text("terms")
    hub = hub_checkpoints.Hub(
        "user/model", private=False, notice=notice, api=api, resume_repo="user/resume"
    )
    hub_checkpoints.push_state(hub, tmp_path, "job")
    assert ("NOTICE", "main") in api.calls


def test_last_vanishing_while_it_is_relinked_is_no_checkpoint_yet(
    tmp_path, monkeypatch
):
    (tmp_path / "000100").mkdir()

    def gone(path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(hub_checkpoints.os, "readlink", gone)
    assert hub_checkpoints.ready(tmp_path) == []
