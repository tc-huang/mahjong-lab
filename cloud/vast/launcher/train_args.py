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

"""train_args: the lerobot-train arguments a training task runs with, worked
out here as the host will, so that launch can show them before renting."""

import os
import subprocess
import sys

import hub_repos

from launcher import store

SCRIPT = store.REPO / "scripts/train/train_lerobot.sh"
SOURCES = ("script", "job", "yours")
"""Where an argument comes from: train_lerobot.sh (its presets and the paths
it adds), the task's TRAIN_DEFAULTS, and TRAIN_ARGS, which launch takes after
--."""


def _key(arg: str) -> str:
    return arg.split("=", 1)[0]


def _resolve(policy: str, env: dict[str, str], args: list[str]) -> list[str]:
    """What train_lerobot.sh would run lerobot-train with, one argument each."""
    done = subprocess.run(
        ["bash", str(SCRIPT), policy, *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        sys.exit(f"train_lerobot.sh refuses these arguments: {done.stderr.strip()}")
    lines = done.stdout.splitlines()[1:]
    return [line.strip().removesuffix(" \\") for line in lines]


def describe(task: dict, overrides: dict[str, str]) -> str | None:
    """The arguments the training task with overrides runs lerobot-train with,
    each with where it comes from and what it replaced; None for a task that
    does not train through train_lerobot.sh."""
    if "train_lerobot.sh" not in (task.get("run") or ""):
        return None
    envs = hub_repos.task_envs(task, overrides)
    policy = envs["POLICY"]
    dataset = envs.get("DATASET") or envs.get("DATASET_REPO", "").rsplit("/", 1)[-1]
    job = f"{policy}_YYYYMMDD_HHMMSS"
    env = {
        "PATH": os.environ["PATH"],
        "HOME": "/root",
        "PRINT_COMMAND": "1",
        "TRAIN_UNAME": "Linux",
        "AMP": envs.get("AMP", ""),
        "DATASET_ROOT": f"~/datasets/{dataset}",
        "DATASET_REPO_ID": envs.get("DATASET_REPO", ""),
        "JOB_NAME": job,
        "OUTPUT_DIR": f"~/sky_workdir/outputs/lerobot/{job}",
        "PI05_PATH": "~/pi05_base",
    }
    if envs.get("RESUME") == "1":
        env["RESUME_FROM"] = (
            "~/resume/checkpoints/NEWEST/pretrained_model/train_config.json"
        )
    defaults = envs.get("TRAIN_DEFAULTS", "").split()
    given = envs.get("TRAIN_ARGS", "").split()
    base = _resolve(policy, env, [])
    with_job = _resolve(policy, env, defaults)
    final = _resolve(policy, env, defaults + given)
    job_keys = {_key(a) for a in defaults}
    given_keys = {_key(a) for a in given}
    rows = []
    for arg in final:
        key = _key(arg)
        if key in given_keys:
            source, lower = "yours", with_job
        elif key in job_keys:
            source, lower = "job", base
        else:
            source, lower = "script", base
        before = next((a for a in lower if _key(a) == key), None)
        note = (
            f" (was {before.split('=', 1)[1]})"
            if before and before != arg and "=" in before
            else ""
        )
        rows.append((arg, source + note))
    width = max(len(arg) for arg, _ in rows)
    body = "\n".join(f"  {arg.ljust(width)}  {source}" for arg, source in rows)
    return f"lerobot-train arguments, as the host runs them:\n{body}"
