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
checkpoint being written. Runs in the repository's uv environment.

    uv run --no-dev python cloud/jobs/hub_checkpoints.py --repo <user>/<model> \\
        --checkpoints outputs/lerobot/<job>/checkpoints --job <job> \\
        -- scripts/train/train_lerobot.sh act --steps=50000

Every --every seconds, each step directory of --checkpoints that lerobot has
finished saving (checkpoints/last links to a step only once its directory is
complete) has its pretrained_model pushed to the branch step-<step>, once;
a push that fails is tried again the next time. Once the command ends, what
is left is pushed, and the last checkpoint also to main. --card goes to
main's README.md before the command starts, which also checks that the token
can write the repo, and --notice to the repo's NOTICE with every push, each --attach beside every
checkpoint, e.g. training_seeds.json (src/data/training_seeds.py), and
--logs, the training's local Trackio store, to its trackio/.
--no-checkpoints pushes the card alone. --resume-repo, a private repo made
if missing, also gets the newest saved checkpoint whole, training_state
included, under checkpoints/<step>/, the layout lerobot-train resumes from
with --resume=true --config_path=<repo>; older ones not yet pushed when a
newer is ready are skipped. It is pushed from here, beside the training,
whereas lerobot's own --save_checkpoint_to_hub stalls the training for the
upload of each. Each push's commit message names
GIT_COMMIT, the code's commit, if set. Without --repo, the command runs
and nothing is pushed. Exits with the command's code, or 1 if it succeeded
but a last push failed.
"""

import argparse
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LOGS = "trackio"
"""Where in the model repo the training's local Trackio store goes."""
PUSHED = ".pushed"
"""Marks a step directory whose pretrained_model is on the Hub."""
RESUMED = ".resumed"
"""Marks a step directory pushed whole to the resume repo, or skipped for a
newer one."""


def ready(checkpoints: Path, marker: str = PUSHED) -> list[Path]:
    """The step directories lerobot has finished saving and none has marked,
    oldest first."""
    last = checkpoints / "last"
    if not last.is_symlink():
        return []
    newest = int(last.resolve().name)
    steps = [p for p in checkpoints.iterdir() if p.name.isdigit()]
    return sorted(
        (p for p in steps if int(p.name) <= newest and not (p / marker).exists()),
        key=lambda p: int(p.name),
    )


class Hub:
    """Pushes to one model repo, made private unless public says otherwise."""

    def __init__(
        self,
        repo: str,
        private: bool,
        notice: Path | None,
        api=None,
        attach: tuple[Path, ...] = (),
        logs: Path | None = None,
        resume_repo: str = "",
    ):
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        self.api, self.repo, self.notice = api, repo, notice
        self.attach, self.logs = attach, logs
        api.create_repo(repo, private=private, exist_ok=True)
        self.resume_repo = resume_repo
        if resume_repo:
            api.create_repo(resume_repo, private=True, exist_ok=True)

    def push_state(self, step: Path, message: str) -> None:
        """step, the whole checkpoint directory, to the resume repo."""
        if sha := os.environ.get("GIT_COMMIT"):
            message = f"{message} (code {sha})"
        self.api.upload_folder(
            repo_id=self.resume_repo, folder_path=step,
            path_in_repo=f"checkpoints/{step.name}",
            ignore_patterns=[PUSHED, RESUMED], commit_message=message,
        )  # fmt: skip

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
    if hub.resume_repo:
        ok = push_state(hub, checkpoints, job) and ok
    return ok


def push_state(hub: Hub, checkpoints: Path, job: str) -> bool:
    """Push the newest saved checkpoint whole to the resume repo, skipping the
    older ones, which resume nothing a newer does not; False if the push
    failed, to be tried again."""
    pending = ready(checkpoints, RESUMED)
    for older in pending[:-1]:
        (older / RESUMED).touch()
    if not pending:
        return True
    step = pending[-1]
    try:
        hub.push_state(step, f"{job} step {step.name}")
    # Whatever the Hub or the network raised, the next round tries again.
    except Exception as error:  # noqa: BLE001
        print(
            f"[hub] step {step.name} not pushed to {hub.resume_repo}: {error}",
            flush=True,
        )
        return False
    (step / RESUMED).touch()
    print(f"[hub] pushed step {step.name} whole to {hub.resume_repo}", flush=True)
    return True


def run(args: argparse.Namespace, hub: Hub | None) -> int:
    """Run the command, pushing as it saves; its exit code, or 1 if it
    succeeded and a last push failed."""
    if hub is not None and args.card is not None:
        hub.push(args.card, "main", f"Card for {args.job}")
    pushing = hub if args.push_checkpoints else None
    trainer = subprocess.Popen(args.command)
    try:
        while trainer.poll() is None:
            if pushing is not None:
                push_ready(pushing, args.checkpoints, args.job)
            time.sleep(args.every)
    finally:
        if trainer.poll() is None:
            trainer.terminate()
            trainer.wait()
    code = trainer.returncode
    if pushing is None:
        return code
    ok = push_ready(pushing, args.checkpoints, args.job)
    last = args.checkpoints / "last"
    if last.is_symlink():
        step = last.resolve()
        try:
            pushing.push(
                step / "pretrained_model", "main", f"{args.job} step {step.name}"
            )
        # Whatever the Hub or the network raised, the exit code reports it.
        except Exception as error:  # noqa: BLE001
            print(f"[hub] main not pushed: {error}", flush=True)
            ok = False
    return code if code or ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--repo", default="", help="empty: push nothing")
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--card", type=Path, default=None)
    parser.add_argument("--notice", type=Path, default=None)
    parser.add_argument(
        "--attach",
        type=Path,
        action="append",
        default=[],
        help="a file each checkpoint carries beside it, e.g. training_seeds.json",
    )
    parser.add_argument(
        "--logs",
        type=Path,
        default=None,
        help="the local Trackio directory, pushed to trackio/ with each checkpoint",
    )
    parser.add_argument(
        "--resume-repo",
        default="",
        help="a private repo that gets the newest checkpoint whole, to resume from",
    )
    parser.add_argument("--public", action="store_true", help="make a new repo public")
    parser.add_argument(
        "--no-checkpoints", dest="push_checkpoints", action="store_false"
    )
    parser.add_argument("--every", type=float, default=120.0, help="seconds")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    if not args.command:
        parser.error("give the training command after --")
    hub = (
        Hub(
            args.repo,
            not args.public,
            args.notice,
            attach=tuple(args.attach),
            logs=args.logs,
            resume_repo=args.resume_repo,
        )
        if args.repo
        else None
    )
    sys.exit(run(args, hub))


if __name__ == "__main__":
    main()
