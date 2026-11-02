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

"""What goes to the host: the commit's code, and the task's scripts with its
envs and secrets. A task yaml is read as the commit to run has it, so that its
envs, setup and run are those of the code they run."""

import io
import os
import shlex
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

import yaml

from launcher import store

IMAGE = "vastai/base-image:cuda-12.8.1-auto"
MAIN_SH = (Path(__file__).parent / "host_scripts/main.sh").read_text()
SECRET_SOURCES = {"HF_TOKEN": "HF_TOKEN_JOBS"}
"""The shell or .env name a secret is read from where it differs: the host
gets the organization's token for HF_TOKEN (cloud/README.md)."""
GITHUB_REPO = "tc-huang/mahjong-lab"
GITHUB_TOKEN = "GITHUB_TOKEN_JOBS"
"""The shell or .env name of a fine-grained token that reads GITHUB_REPO's
contents alone. It goes to the host over ssh's stdin, and is not written there."""
UPSTREAM = store.REPO / "assets/robots/so_follower/upstream"
"""fetch_so_arm.py's destinations, not in git; each it filled holds
.source.json."""


def commit_to_run(given: str | None) -> str:
    """The full SHA of the commit to run: given's, or, if none is, HEAD's,
    which a working tree with uncommitted changes, untracked files among
    them, refuses, as they would not go up with it."""
    if given is None:
        dirty = subprocess.run(
            ["git", "-C", str(store.REPO), "status", "--porcelain", "--", "."],
            check=False,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if dirty:
            sys.exit(
                f"uncommitted changes in {store.REPO}: commit them, or name --commit"
            )
        given = "HEAD"
    return full_sha(given)


def full_sha(commit: str) -> str:
    """commit, a SHA, its prefix, a branch or a tag, as its full SHA."""
    out = subprocess.run(
        ["git", "-C", str(store.REPO), "rev-parse", "--verify", f"{commit}^{{commit}}"],
        check=False,
        capture_output=True,
        text=True,
    )
    if out.returncode:
        sys.exit(f"not a commit: {commit}")
    return out.stdout.strip()


def task_at(path: Path, commit: str) -> dict:
    """The task yaml at path as commit has it, or as it is here if commit does
    not hold it, e.g. a task outside the repository."""
    try:
        relative = path.resolve().relative_to(store.REPO)
    except ValueError:
        return yaml.safe_load(path.read_text())
    shown = subprocess.run(
        ["git", "-C", str(store.REPO), "show", f"{commit}:./{relative}"],
        check=False,
        capture_output=True,
    )
    return yaml.safe_load(path.read_text() if shown.returncode else shown.stdout)


def code_archive(commit: str) -> bytes:
    """A tar of commit's files, to upload when the host cannot fetch them."""
    return subprocess.run(
        ["git", "-C", str(store.REPO), "archive", "--format=tar", commit],
        check=True,
        capture_output=True,
    ).stdout


def meshes_archive() -> bytes | None:
    """A tar of the arm's meshes that fetch_so_arm.py fetched here, if any: setup
    then finds them up to date and makes no GitHub API calls, as hosts sharing
    an IP had used up the anonymous limit."""
    meshes = sorted(stamp.parent for stamp in UPSTREAM.glob("*/.source.json"))
    if not meshes:
        return None

    def keep(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if Path(info.name).name.startswith("._") or info.name.endswith(".DS_Store"):
            return None
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT) as dst:
        for directory in meshes:
            dst.add(
                directory, arcname=str(directory.relative_to(store.REPO)), filter=keep
            )
    print("with the arm's fetched meshes:", " ".join(d.name for d in meshes))
    return out.getvalue()


def github_token() -> str | None:
    """The fine-grained, read-only token for the host to fetch the code with."""
    return os.environ.get(GITHUB_TOKEN) or dotenv().get(GITHUB_TOKEN)


def on_github(commit: str, token: str) -> bool:
    """Whether the host can fetch commit from GitHub with token."""
    request = urllib.request.Request(
        f"https://api.github.com/repos/{GITHUB_REPO}/commits/{commit}",
        headers={"Authorization": f"Bearer {token}", "User-Agent": "vast.py"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30):
            return True
    except (urllib.error.URLError, TimeoutError):
        return False


def tarball_url(commit: str) -> str:
    return f"https://api.github.com/repos/{GITHUB_REPO}/tarball/{commit}"


def task_envs(task: dict, overrides: dict[str, str] | None = None) -> dict[str, str]:
    """The task's envs as strings, overrides over them."""
    envs = {k: "" if v is None else str(v) for k, v in (task.get("envs") or {}).items()}
    return envs | (overrides or {})


def dotenv() -> dict[str, str]:
    """What the repository's .env sets."""
    env_file = store.REPO / ".env"
    values = {}
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
    return values


def hub_token() -> str | None:
    """The token the host gets for the Hub, to read here what it wrote; None
    leaves it to huggingface_hub's own login."""
    source = SECRET_SOURCES["HF_TOKEN"]
    return os.environ.get(source) or dotenv().get(source)


def secret_values(names: dict[str, str | None]) -> dict[str, str]:
    """Each of names from the shell, else the repository's .env, else the
    value the task gives it."""
    in_dotenv = dotenv()
    out = {}
    for name, given in names.items():
        value = os.environ.get(name) or in_dotenv.get(name) or given
        if not value:
            sys.exit(f"the task needs {name}: export it or add it to .env")
        out[name] = value
    return out


def scripts(
    task: dict,
    overrides: dict[str, str],
    left_out: tuple[str, ...] = (),
    commit: str | None = None,
) -> dict[str, str]:
    """The files the instance runs, by name. overrides set the task's envs,
    and the secrets in left_out are not written. commit goes to GIT_COMMIT
    whatever overrides say, as the host has no .git to ask, and the image to
    IMAGE, which a container cannot tell itself."""
    envs = task_envs(task)
    unknown = set(overrides) - set(envs)
    if unknown:
        sys.exit(f"not envs of the task: {sorted(unknown)}")
    envs.update(overrides)
    if commit:
        envs["GIT_COMMIT"] = commit
    envs["IMAGE"] = IMAGE
    declared = task.get("secrets") or {}
    unknown = set(left_out) - set(declared)
    if unknown:
        sys.exit(f"not secrets of the task: {sorted(unknown)}")
    wanted = {k: v for k, v in declared.items() if k not in left_out}
    sourced = {k: v for k, v in SECRET_SOURCES.items() if k in wanted}
    secrets = secret_values({k: v for k, v in wanted.items() if k not in sourced})
    for name, source in sourced.items():
        secrets[name] = secret_values({source: None})[source]

    def exports(values: dict[str, str]) -> str:
        return "".join(f"export {k}={shlex.quote(v)}\n" for k, v in values.items())

    return {
        "env.sh": exports(envs),
        "secrets.sh": exports(secrets),
        "setup.sh": task["setup"],
        "run.sh": task["run"],
        "main.sh": MAIN_SH,
    }
