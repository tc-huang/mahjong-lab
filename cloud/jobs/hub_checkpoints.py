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

"""Run a training command and push each checkpoint it saves to a Hub model
repo while it trains, so a host that stops or dies mid-run loses at most the
checkpoint being written. train.py's run calls it, in the repository's uv
environment.

Every EVERY_SECONDS, each step directory that lerobot has finished saving
(checkpoints/last links to a step only once its directory is complete) has its
pretrained_model pushed to the branch step-<step>, once; a push that fails is
tried again the next time. Once the command ends, what is left is pushed, and,
if it succeeded, the last checkpoint also to main: a failed run's stay on their
branches. A card goes to main's README.md before the
command starts, which also checks that the token can write the repo. Hub pushes
the notice to the repo's NOTICE with every push, each attached file beside every
checkpoint, e.g. training_seeds.json (src/data/training_seeds.py), and logs, the
training's local Trackio store, to its trackio/. Each push's commit message
names GIT_COMMIT, the code's commit, if set.
"""

import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

EVERY_SECONDS = 120.0
LOGS = "trackio"
"""Where in the model repo the training's local Trackio store goes."""
PUSHED = ".pushed"
"""Marks a step directory whose pretrained_model is on the Hub."""


def ready(checkpoints: Path) -> list[Path]:
    """The step directories lerobot has finished saving and not yet pushed,
    oldest first."""
    last = checkpoints / "last"
    if not last.is_symlink():
        return []
    newest = int(last.resolve().name)
    steps = [p for p in checkpoints.iterdir() if p.name.isdigit()]
    return sorted(
        (p for p in steps if int(p.name) <= newest and not (p / PUSHED).exists()),
        key=lambda p: int(p.name),
    )


class Hub:
    """Pushes to one model repo, made private or public if it is new."""

    def __init__(
        self,
        repo: str,
        private: bool,
        notice: Path | None,
        api=None,
        attach: tuple[Path, ...] = (),
        logs: Path | None = None,
    ):
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        self.api, self.repo, self.notice = api, repo, notice
        self.attach, self.logs = attach, logs
        api.create_repo(repo, private=private, exist_ok=True)

    def push(self, src: Path, revision: str, message: str) -> None:
        """src, a directory or a card, to revision, with the notice."""
        if sha := os.environ.get("GIT_COMMIT"):
            message = f"{message} (code {sha})"
        if revision != "main":
            self.api.create_branch(self.repo, branch=revision, exist_ok=True)
        if src.is_dir():
            self.api.upload_folder(
                repo_id=self.repo, folder_path=src, revision=revision,
                commit_message=message,
            )  # fmt: skip
            for path in self.attach:
                self.api.upload_file(
                    path_or_fileobj=path, path_in_repo=path.name, repo_id=self.repo,
                    revision=revision, commit_message=f"Add {path.name}",
                )  # fmt: skip
            if self.logs is not None and self.logs.is_dir():
                with tempfile.TemporaryDirectory() as temporary:
                    snapshot = Path(temporary) / LOGS
                    shutil.copytree(
                        self.logs,
                        snapshot,
                        ignore=shutil.ignore_patterns("*.db", "*.db-wal", "*.db-shm"),
                    )
                    for db in self.logs.glob("*.db"):
                        source = sqlite3.connect(
                            f"{db.resolve().as_uri()}?mode=ro", uri=True
                        )
                        destination = sqlite3.connect(snapshot / db.name)
                        try:
                            source.backup(destination)
                        finally:
                            destination.close()
                            source.close()
                    self.api.upload_folder(
                        repo_id=self.repo, folder_path=snapshot, path_in_repo=LOGS,
                        revision=revision, commit_message="Add the Trackio run so far",
                    )  # fmt: skip
        else:
            self.api.upload_file(
                path_or_fileobj=src, path_in_repo="README.md", repo_id=self.repo,
                revision=revision, commit_message=message,
            )  # fmt: skip
        if self.notice is not None:
            self.api.upload_file(
                path_or_fileobj=self.notice, path_in_repo="NOTICE", repo_id=self.repo,
                revision=revision, commit_message="Add the notice",
            )  # fmt: skip


def push_ready(hub: Hub, checkpoints: Path, job: str) -> bool:
    """Push every ready checkpoint; False if one failed, to be tried again."""
    ok = True
    for step in ready(checkpoints):
        try:
            hub.push(
                step / "pretrained_model",
                f"step-{step.name}",
                f"{job} step {step.name}",
            )
        # Whatever the Hub or the network raised, the next round tries again.
        except Exception as error:  # noqa: BLE001
            print(f"[hub] step {step.name} not pushed: {error}", flush=True)
            ok = False
            continue
        (step / PUSHED).touch()
        print(
            f"[hub] pushed step {step.name} to {hub.repo}@step-{step.name}", flush=True
        )
    return ok


def run(
    command: list[str],
    checkpoints: Path,
    job: str,
    hub: Hub | None,
    card: Path | None = None,
    every: float = EVERY_SECONDS,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> int:
    """Run command from cwd with env, pushing to hub, if any, what it saves in
    checkpoints; its exit code, or 1 if it succeeded and a last push failed."""
    if hub is not None and card is not None:
        hub.push(card, "main", f"Card for {job}")
    trainer = subprocess.Popen(command, cwd=cwd, env=env)
    try:
        while trainer.poll() is None:
            if hub is not None:
                push_ready(hub, checkpoints, job)
            time.sleep(every)
    finally:
        if trainer.poll() is None:
            trainer.terminate()
            trainer.wait()
    code = trainer.returncode
    if hub is None:
        return code
    ok = push_ready(hub, checkpoints, job)
    last = checkpoints / "last"
    if code == 0 and last.is_symlink():
        step = last.resolve()
        try:
            hub.push(step / "pretrained_model", "main", f"{job} step {step.name}")
        # Whatever the Hub or the network raised, the exit code reports it.
        except Exception as error:  # noqa: BLE001
            print(f"[hub] main not pushed: {error}", flush=True)
            ok = False
    return code if code or ok else 1
