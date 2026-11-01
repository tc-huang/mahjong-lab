"""What goes to the host: the commit's code, and the task's scripts with its
envs and secrets. A task yaml is read as the commit to run has it, so that its
envs, setup and run are those of the code they run."""

import io
import os
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

import yaml

from launcher import store

IMAGE = "vastai/base-image:cuda-12.8.1-auto"
MAIN_SH = (Path(__file__).parent / "host_scripts/main.sh").read_text()
SECRET_SOURCES = {"HF_TOKEN": "HF_TOKEN_JOBS"}
"""The shell or .env name a secret is read from where it differs: the host
gets the organization's token for HF_TOKEN (cloud/jobs/hub_repos.py)."""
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


def at_commit(path: Path, commit: str) -> Path:
    """path as commit has it, written under OUT; path itself if commit does
    not hold it, e.g. a task outside the repository."""
    try:
        relative = path.resolve().relative_to(store.REPO)
    except ValueError:
        return path
    shown = subprocess.run(
        ["git", "-C", str(store.REPO), "show", f"{commit}:./{relative}"],
        check=False,
        capture_output=True,
    )
    if shown.returncode:
        return path
    out = store.OUT / "at_commit" / commit / relative
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(shown.stdout)
    return out


def code_archive(commit: str) -> bytes:
    """A tar of commit's files, with the arm's meshes that fetch_so_arm.py
    fetched here added: setup then finds them up to date and makes no GitHub
    API calls, as hosts sharing an IP had used up the anonymous limit."""
    archive = subprocess.run(
        ["git", "-C", str(store.REPO), "archive", "--format=tar", commit],
        check=True,
        capture_output=True,
    ).stdout
    meshes = sorted(stamp.parent for stamp in UPSTREAM.glob("*/.source.json"))
    if not meshes:
        return archive

    def keep(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if Path(info.name).name.startswith("._") or info.name.endswith(".DS_Store"):
            return None
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    out = io.BytesIO()
    with (
        tarfile.open(fileobj=io.BytesIO(archive)) as src,
        tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT) as dst,
    ):
        for member in src:
            dst.addfile(member, src.extractfile(member) if member.isfile() else None)
        for directory in meshes:
            dst.add(directory, arcname=str(directory.relative_to(store.REPO)), filter=keep)
    print("with the arm's fetched meshes:", " ".join(d.name for d in meshes))
    return out.getvalue()


def secret_values(names: dict[str, str | None]) -> dict[str, str]:
    """Each of names from the shell, else the repository's .env, else the
    value the task gives it."""
    dotenv = {}
    env_file = store.REPO / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                dotenv[key.strip()] = value.strip().strip("'\"")
    out = {}
    for name, given in names.items():
        value = os.environ.get(name) or dotenv.get(name) or given
        if not value:
            sys.exit(f"the task needs {name}: export it or add it to .env")
        out[name] = value
    return out


def image(task_path: Path) -> str:
    """The image the task runs on: the public one its resources name, else
    IMAGE."""
    task = yaml.safe_load(task_path.read_text())
    name = (task.get("resources") or {}).get("image_id") or ""
    if not name:
        return IMAGE
    if not name.startswith("docker:"):
        sys.exit(f"{task_path.name}: image_id {name} is not docker:")
    return name.removeprefix("docker:")


def scripts(
    task_path: Path,
    overrides: dict[str, str],
    left_out: tuple[str, ...] = (),
    commit: str | None = None,
    image_name: str | None = None,
) -> dict[str, str]:
    """The files the instance runs, by name. overrides set the task's envs,
    as sky launch --env does, and the secrets in left_out are not written.
    commit goes to GIT_COMMIT whatever overrides say, as the host has no .git
    to ask, and image_name to IMAGE, which a container cannot tell itself."""
    task = yaml.safe_load(task_path.read_text())
    envs = {k: "" if v is None else str(v) for k, v in (task.get("envs") or {}).items()}
    unknown = set(overrides) - set(envs)
    if unknown:
        sys.exit(f"not envs of {task_path.name}: {sorted(unknown)}")
    envs.update(overrides)
    if commit:
        envs["GIT_COMMIT"] = commit
    if image_name:
        envs["IMAGE"] = image_name
    declared = task.get("secrets") or {}
    unknown = set(left_out) - set(declared)
    if unknown:
        sys.exit(f"not secrets of {task_path.name}: {sorted(unknown)}")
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
