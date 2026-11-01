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

"""The Hub repos a job writes, opened before a host is rented, so that the
host needs no more than to write them and a wrong name or a token that
cannot write them stops the launch here rather than on a billing host.

Every repo is opened, and written, with HF_TOKEN_JOBS, a fine-grained
token of the organization ORG alone: it can open and write the
organization's repos and none of the account's, and is the HF_TOKEN the
launchers give the host. A repo is public unless HUB_PRIVATE=1; one there
already keeps its visibility.

What a job writes follows its envs, the task yaml's with the launch's
over them, and what its run runs:

- the record job, with HUB_DATASET: the dataset and its failed episodes'
  <dataset>_failed (record.py). HUB_DATASET may name the owner alone,
  e.g. tc-huang-mahjong, and is then made <owner>/<the dataset's name>,
  which RECORD_ARGS and PHYSICS set (mahjong_lab.dataset_names);
- a training job, HUB_REPO, and RESUME_REPO, always private: it holds the
  optimizer state with the weights;
- the eval job, with RECORD=1 and HUB_OWNER, each evaluation's recorded
  episodes' <HUB_OWNER>/<model>_eval[...] (eval.py); the dagger job, with
  HUB_OWNER, its collection's <HUB_OWNER>/<model>_dagger[...].

Run by vast.py before it rents, and by hand as

    uv run python cloud/jobs/hub_repos.py <task.yaml> [KEY=VALUE ...]

which prints the envs it set, KEY=VALUE a line, for the launch to pass.
"""

import os
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
ORG = "tc-huang-mahjong"
TOKEN = "HF_TOKEN_JOBS"


def job_of(task: dict) -> str:
    """Which job the task is, by what its run runs."""
    run = task.get("run") or ""
    for job in ("record", "eval", "dagger"):
        if f"cloud/jobs/{job}.py" in run:
            return job
    if "hub_checkpoints.py" in run:
        return "train"
    return "other"


def task_envs(task: dict, overrides: dict[str, str] | None = None) -> dict[str, str]:
    """The task's envs as strings, overrides over them."""
    envs = {k: "" if v is None else str(v) for k, v in (task.get("envs") or {}).items()}
    return envs | (overrides or {})


def record_args(envs: dict[str, str]):
    """record.py's arguments, as RECORD_ARGS and PHYSICS give them."""
    import shlex

    from mahjong_lab.scripts.record_args import parse_args

    argv = shlex.split(envs.get("RECORD_ARGS", ""))
    # --episodes, which the launcher does not use, is the record job's to give.
    argv += ["--episodes", "1", "--physics", envs.get("PHYSICS") or "isaacsim_physx"]
    return parse_args(argv)


def dataset_of(envs: dict[str, str]) -> str:
    """The name of the dataset RECORD_ARGS record on PHYSICS."""
    from mahjong_lab.dataset_names import dataset_name

    return dataset_name(record_args(envs))


def plan(
    task: dict, envs: dict[str, str]
) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """The envs to set over envs, and the (repo, repo type) the job writes."""
    job = job_of(task)
    if job == "record" and envs.get("HUB_DATASET"):
        from mahjong_lab.dataset_names import FAILED, hub_name_mismatch

        name = dataset_of(envs)
        hub = envs["HUB_DATASET"]
        if "/" not in hub:
            hub = f"{hub}/{name}"
        if why := hub_name_mismatch(hub, name):
            sys.exit(why)
        return {"HUB_DATASET": hub}, [(hub, "dataset"), (hub + FAILED, "dataset")]
    if job == "train" and envs.get("HUB_REPO"):
        return {}, [(envs["HUB_REPO"], "model")]
    if job == "eval" and envs.get("RECORD") == "1" and envs.get("HUB_OWNER"):
        from eval import runs

        from mahjong_lab.dataset_names import run_name

        owner = envs["HUB_OWNER"]
        return {}, [
            (f"{owner}/{run_name(repo, rev, 'eval', steps)}", "dataset")
            for repo, rev, steps, _ in runs(envs)
        ]
    if job == "dagger" and envs.get("HUB_OWNER"):
        from mahjong_lab.dataset_names import N_ACTION_STEPS, run_name

        steps = envs.get("N_ACTION_STEPS") or N_ACTION_STEPS
        name = run_name(envs["REPO"], envs.get("REV") or "main", "dagger", steps)
        return {}, [(f"{envs['HUB_OWNER']}/{name}", "dataset")]
    return {}, []


def dotenv(repo: Path = REPO) -> dict[str, str]:
    """What the repository's .env sets."""
    env_file = repo / ".env"
    values = {}
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
    return values


def token() -> str:
    """HF_TOKEN_JOBS from the shell, else the repository's .env."""
    value = os.environ.get(TOKEN) or dotenv().get(TOKEN)
    if not value:
        sys.exit(f"{TOKEN}, a token of {ORG}, is not in the shell or .env")
    return value


def open_repos(
    repos: list[tuple[str, str]], private: bool, api=None, dry: bool = False
) -> None:
    """Open each of repos that is not there yet, private or public, and
    exit unless the token can write each; with dry, only say which."""
    if dry:
        for repo, kind in repos:
            print(f"[hub] {kind} {repo}: to open", file=sys.stderr, flush=True)
        return
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token())
    for repo, kind in repos:
        api.create_repo(repo, repo_type=kind, private=private, exist_ok=True)
        try:
            api.auth_check(repo, repo_type=kind, write=True)
        except Exception as error:  # noqa: BLE001
            sys.exit(f"{TOKEN} cannot write {kind} {repo}: {error}")
        print(f"[hub] {kind} {repo}: ready", file=sys.stderr, flush=True)


def prepare(
    task: dict, overrides: dict[str, str], api=None, dry: bool = False
) -> dict[str, str]:
    """Open the repos the task with overrides writes, or with dry only say
    which; the envs to set over overrides."""
    envs = task_envs(task, overrides)
    updates, repos = plan(task, envs)
    open_repos(repos, envs.get("HUB_PRIVATE") == "1", api, dry)
    if job_of(task) == "train" and envs.get("RESUME_REPO"):
        open_repos([(envs["RESUME_REPO"], "model")], True, api, dry)
    return updates


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    overrides = dict(pair.split("=", 1) for pair in sys.argv[2:])
    task = yaml.safe_load(Path(sys.argv[1]).read_text())
    for key, value in prepare(task, overrides).items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
