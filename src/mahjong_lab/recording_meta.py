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
import json
import os
import platform
import subprocess
import time
from pathlib import Path

RECORDING = "recording.json"
"""The file in a dataset's meta/."""
VARIABLE = frozenset({"episodes", "out", "root", "device"})
"""record.py's arguments that may differ between a dataset's stretches:
how many episodes it is to hold, where files go and what simulates; every
other one, a new one included, has to match."""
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


SEEDS = """
import json, sys
from pathlib import Path
import pandas as pd
seeds = set()
for path in sorted(Path(sys.argv[1], "data").rglob("*.parquet")):
    try:
        frames = pd.read_parquet(path, columns=["scene.episode"])
    except (KeyError, ValueError):
        print("null")
        sys.exit()
    seeds.update(int(e[0]) for e in frames["scene.episode"])
print(json.dumps(sorted(seeds)))
"""
"""Prints the seeds a dataset's episodes drew from, or null if they do not
say (no scene.episode); run with pandas, in the project's uv environment,
as Isaac Lab's lacks it."""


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


def cpu() -> str:
    """The CPU's model and its count of logical cores."""
    model = platform.processor() or platform.machine()
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    return f"{model}, {os.cpu_count()} cores"


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log_stretch(
    dataset_dir: Path,
    ident: dict,
    root: Path,
    started: str,
    episodes: tuple[int, int],
    seeds: list[int] | None,
    gpu: str | None,
) -> None:
    """Add a stretch to the dataset's recording.json, writing it with ident
    if the dataset has none: when it ran, on what, the episodes it added
    (from, to) and the seeds of its chunks."""
    path = dataset_dir / "meta" / RECORDING
    kept = read(dataset_dir) or {"identity": ident, "stretches": []}
    kept["stretches"].append(
        {
            "commit": commit(root),
            "started": started,
            "ended": now(),
            "episodes": list(episodes),
            "seeds": seeds,
            "gpu": gpu,
            "cpu": cpu(),
        }
    )
    path.write_text(json.dumps(kept, indent=2) + "\n")
