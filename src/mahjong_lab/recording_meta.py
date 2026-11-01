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

"""A recorded dataset's meta/recording.json: what it was recorded with, for
a resumed recording to add only episodes recorded alike, and a log of each
stretch recorded. No Isaac Lab import, so the tests run without it.

The identity is record.py's arguments but VARIABLE's, the hash of the code
and assets the episodes depend on (DATA_CODE), and Isaac Lab's commit
(ISAACLAB_REF, as the jobs set it). A commit that changes none of them
resumes; one that does, or other arguments, does not. A resumed recording
must also go on from new seeds: those the dataset's episodes drew from
(scene.episode) lie from --seed up to, not including, the next chunk's.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from pathlib import Path

RECORDING = "recording.json"
"""The file in a dataset's meta/."""
VARIABLE = frozenset({"episodes", "out", "root", "device", "workers", "worker_chunks"})
"""record.py's arguments that may differ between a dataset's stretches:
how many episodes it is to hold, where files go, what simulates and in how
many processes; every other one, a new one included, has to match."""
DATA_CODE = ("src/mahjong_lab", "src/data", "assets", "pyproject.toml", "uv.lock")
"""What the episodes depend on, under the project's root."""
NOT_DATA_DIRS = frozenset({"__pycache__", "docs", "media"})
NOT_DATA = frozenset(
    {
        # Fetched by fetch_so_arm.py and built by build_so_follower.py,
        # both of which DATA_CODE holds with the pinned sources.
        "assets/robots/so_follower/upstream",
        "assets/robots/so_follower/webcam_mount_wrist.usdc",
        "assets/robots/so_follower/wrist_camera_insert.usdc",
    }
)


class Mismatch(RuntimeError):
    """A dataset that a recording cannot add to."""


def data_files(root: Path) -> list[Path]:
    """DATA_CODE's files under root, relative to it, sorted."""
    out = []
    for name in DATA_CODE:
        top = root / name
        for path in [top] if top.is_file() else top.rglob("*"):
            rel = path.relative_to(root)
            if (
                path.is_file()
                and path.suffix != ".md"
                and not NOT_DATA_DIRS & set(rel.parts)
                and not any(rel.as_posix().startswith(p) for p in NOT_DATA)
            ):
                out.append(rel)
    return sorted(out)


def data_code_hash(root: Path) -> str:
    """The sha256 of data_files, by path and content."""
    digest = hashlib.sha256()
    for rel in data_files(root):
        digest.update(rel.as_posix().encode() + b"\0")
        digest.update((root / rel).read_bytes())
    return digest.hexdigest()


def identity(args: argparse.Namespace, root: Path) -> dict:
    """What args record with, as recording.json keeps it."""
    out = {
        "args": {k: v for k, v in sorted(vars(args).items()) if k not in VARIABLE},
        "data_code": data_code_hash(root),
        "isaaclab_ref": os.environ.get("ISAACLAB_REF") or None,
    }
    return json.loads(json.dumps(out, default=str))


def read(dataset_dir: Path) -> dict | None:
    path = dataset_dir / "meta" / RECORDING
    return json.loads(path.read_text()) if path.exists() else None


def differences(kept: dict, now: dict) -> list[str]:
    """What tells now's identity from the kept one, one line each."""
    out = []
    old, new = kept.get("args", {}), now["args"]
    for key in sorted(old.keys() | new.keys()):
        if old.get(key, "(none)") != new.get(key, "(none)"):
            out.append(
                f"--{key.replace('_', '-')}: {old.get(key)} then, {new.get(key)} now"
            )
    for key in ("data_code", "isaaclab_ref"):
        if kept.get(key) != now[key]:
            out.append(f"{key}: {kept.get(key)} then, {now[key]} now")
    return out


SEEDS = (
    "import json, sys; from pathlib import Path;"
    " from data.training_seeds import held_seeds;"
    " print(json.dumps(held_seeds(Path(sys.argv[1]))))"
)
"""Prints src/data/training_seeds.py's held_seeds of a dataset, or null;
run in the project's uv environment, as Isaac Lab's lacks pandas."""


def held_seeds(dataset_dir: Path, python: list[str]) -> set[int] | None:
    """The seeds the dataset's episodes drew from, by SEEDS run with python;
    None if they do not say."""
    out = subprocess.run(
        [*python, "-c", SEEDS, str(dataset_dir)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    seeds = json.loads(out)
    return None if seeds is None else set(seeds)


def check_resume(
    dataset_dir: Path, now: dict, first_seed: int, next_seed: int, python: list[str]
) -> None:
    """Raise Mismatch unless the dataset at dataset_dir, which holds
    episodes, was recorded as now records and from seeds before next_seed."""
    kept = read(dataset_dir)
    if kept is None:
        raise Mismatch(f"{dataset_dir} has no meta/{RECORDING}: record a new dataset")
    if diff := differences(kept["identity"], now):
        raise Mismatch(f"{dataset_dir} was recorded otherwise:\n  " + "\n  ".join(diff))
    seeds = held_seeds(dataset_dir, python)
    if seeds is None:
        raise Mismatch(f"{dataset_dir}'s episodes do not name their seeds")
    if seeds and (min(seeds) < first_seed or max(seeds) >= next_seed):
        raise Mismatch(
            f"{dataset_dir} holds seeds {min(seeds)} to {max(seeds)}; the next"
            f" chunk's, {next_seed}, has to come after them, from --seed {first_seed}"
        )


def commit(root: Path) -> str | None:
    """GIT_COMMIT, else the checkout's HEAD, -dirty after it if changed."""
    if sha := os.environ.get("GIT_COMMIT"):
        return sha
    git = ["git", "-C", str(root)]
    try:
        head = subprocess.run(
            [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
        status = subprocess.run(
            [*git, "status", "--porcelain", "--", "."],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if head.returncode:
        return None
    return head.stdout.strip() + ("-dirty" if status.stdout else "")


def _sysctl(name: str) -> str | None:
    try:
        out = subprocess.run(
            ["sysctl", "-n", name], capture_output=True, text=True, check=False
        )
    except FileNotFoundError:
        return None
    return out.stdout.strip() or None


def os_name() -> str:
    """The OS: the Linux distribution's name, or macOS and its version."""
    release = Path("/etc/os-release")
    if release.exists():
        for line in release.read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip('"')
    if mac := platform.mac_ver()[0]:
        return f"macOS {mac}"
    return platform.platform()


def cpu() -> str:
    """The CPU's model, from /proc/cpuinfo or macOS's sysctl, and its
    count of logical cores."""
    model = _sysctl("machdep.cpu.brand_string") or platform.machine()
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    return f"{model}, {os.cpu_count()} cores"


def cpu_quota() -> float | None:
    """The cores the container may use, by its cgroup's CPU quota, if it
    has one: a rented host's container saw 48 cores and got 5.8."""
    v2 = Path("/sys/fs/cgroup/cpu.max")
    if v2.exists():
        quota, period = v2.read_text().split()[:2]
        return None if quota == "max" else round(int(quota) / int(period), 1)
    v1 = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    if v1.exists():
        quota_us = int(v1.read_text())
        period_us = int((v1.parent / "cpu.cfs_period_us").read_text())
        return None if quota_us < 0 else round(quota_us / period_us, 1)
    return None


def ram_gb() -> float | None:
    """The machine's memory, from /proc/meminfo or macOS's sysctl."""
    info = Path("/proc/meminfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 2**20, 1)
    memsize = _sysctl("hw.memsize")
    return round(int(memsize) / 2**30, 1) if memsize else None


def installed(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def locked(root: Path, name: str) -> str | None:
    """name's version in root's uv.lock, the uv environment's, which the
    conversion runs in."""
    lines = (root / "uv.lock").read_text().splitlines()
    for here, line in enumerate(lines[:-1]):
        if line == f'name = "{name}"' and lines[here + 1].startswith("version = "):
            return lines[here + 1].split('"')[1]
    return None


def environment(root: Path, gpu: dict | None) -> dict:
    """What a stretch ran on: the OS, CPU, the cores its quota allows,
    memory, gpu (its name, memory, driver and CUDA, from record.py, or
    None), the image IMAGE names, which the launchers set, the host's price
    an hour, HOURLY_USD, which vast.py sets, and the versions the episodes
    depend on; a run outside a container has neither IMAGE nor HOURLY_USD."""
    hourly = os.environ.get("HOURLY_USD")
    return {
        "os": os_name(),
        "cpu": cpu(),
        "cpu_quota": cpu_quota(),
        "ram_gb": ram_gb(),
        "gpu": gpu,
        "image": os.environ.get("IMAGE") or None,
        "hourly_usd": float(hourly) if hourly else None,
        "python": platform.python_version(),
        "isaacsim": installed("isaacsim"),
        "isaaclab": installed("isaaclab"),
        "torch": installed("torch"),
        "lerobot": locked(root, "lerobot"),
    }


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log_stretch(
    dataset_dir: Path,
    ident: dict,
    root: Path,
    started: str,
    episodes: tuple[int, int],
    seeds: list[int] | None,
    argv: list[str],
    gpu: dict | None,
    failed: int | None = None,
    timing: dict | None = None,
) -> None:
    """Add a stretch to the dataset's recording.json, writing it with ident
    if the dataset has none: its commit, when it ran, the episodes it added
    (from, to), the seeds of its chunks, record.py's argv, what it ran on
    (environment), how many episodes failed and where its time went
    (record.py's Timing), if told."""
    path = dataset_dir / "meta" / RECORDING
    kept = read(dataset_dir) or {"identity": ident, "stretches": []}
    kept["stretches"].append(
        {
            "commit": commit(root),
            "started": started,
            "ended": now(),
            "episodes": list(episodes),
            "seeds": seeds,
            "argv": argv,
            "environment": environment(root, gpu),
            "failed": failed,
            "timing": timing,
        }
    )
    path.write_text(json.dumps(kept, indent=2) + "\n")
