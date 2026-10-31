"""The record job's run (cloud/jobs/record.yaml): record a dataset with
mahjong_lab.scripts.record and RECORD_ARGS on PHYSICS, check it and, with
HUB_DATASET, push it there. Runs in Isaac Lab's environment from the
repository's root.

It records only a policy the accept job passed, of the same RECORD_ARGS'
policy, PHYSICS and code (policy_options.key): its record in
outputs/accept/ or, failing that, HUB_DATASET's acceptance/. Without one it
exits 3 before recording anything, unless SKIP_ACCEPTANCE=1. DEVICE
(cuda:0 by default) records elsewhere, e.g. cpu in the CPU image.

A dataset begun elsewhere and pushed resumes from HUB_DATASET's copy, as
record.py resumes from a dataset's count, if its meta/recording.json says
it was recorded alike and from earlier seeds (mahjong_lab.recording_meta).
It records about 1/PUSHES of the episodes at a time (4 by default), or
PUSH_EVERY's many, either in whole rounds of the workers' chunks
(push_step), each stretch checked
(src/data/hover_dwell.py's holds, src/data/check_dataset.py's count and
videos) and pushed before the next, its card written from
meta/recording.json (src/data/recording_card.py); a recording that fails
has the episodes it finished checked and pushed before it exits. A
record.py that crashed, killed by a signal or a worker of it killed so
(record_args' crashed), as OVRTX's segfaults do, is run again and resumes,
until it crashes CRASH_RETRIES times in a row (3 by default) with no new
episode. Exits 3
if the policy was not accepted, 4 or 5 if a check fails, 6 if the push
does, 7 if HUB_DATASET's copy cannot be fetched, 8 if the code's commit is
unknown (git_commit.py) and 9 if HUB_DATASET is not <owner>/<the dataset's
name>, which follows RECORD_ARGS and PHYSICS (mahjong_lab.dataset_names),
else with record.py's code.
"""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from accept import gpu
from git_commit import commit
from policy_options import code_hash, key, policy

from mahjong_lab.dataset_names import FAILED, hub_name_mismatch

ROOT = Path(__file__).resolve().parents[2]
ACCEPTED = ROOT / "outputs/accept"
QUIET = "Failed to find rigid body at"
UV = shutil.which("uv") or str(Path.home() / ".local/bin/uv")


def say(line: str) -> None:
    print(f"[rec] {line}", flush=True)


def uv_python(*args: str, check: bool = False) -> subprocess.CompletedProcess:
    """python in the repository's uv environment, where LeRobot is."""
    return subprocess.run(
        [UV, "run", "--frozen", "--no-dev", "python", *args], cwd=ROOT, check=check
    )


def accepted(name: str, hub_dataset: str) -> dict | None:
    """The acceptance named name: here, or fetched from hub_dataset's."""
    path = ACCEPTED / f"{name}.json"
    if not path.exists() and hub_dataset:
        fetch = (
            "import sys; from huggingface_hub import hf_hub_download; "
            "hf_hub_download(sys.argv[1], 'acceptance/' + sys.argv[2] + '.json', "
            "repo_type='dataset', local_dir=sys.argv[3])"
        )
        uv_python("-c", fetch, hub_dataset, name, str(ACCEPTED.parent))
        fetched = ACCEPTED.parent / "acceptance" / f"{name}.json"
        if fetched.exists():
            ACCEPTED.mkdir(parents=True, exist_ok=True)
            fetched.replace(path)
    return json.loads(path.read_text()) if path.exists() else None


def dataset_dir(argv: list[str], physics: str) -> tuple[Path, int]:
    """Where record.py, given argv on physics, puts the dataset (--root and
    its name, dataset_names) and how many episodes it is to hold."""
    from mahjong_lab.dataset_names import dataset_name
    from mahjong_lab.scripts.record_args import parse_args

    args = parse_args([*argv, "--physics", physics])
    if args.root is None:
        raise SystemExit("RECORD_ARGS needs --root, the datasets' directory")
    return ROOT / args.root / dataset_name(args), args.episodes


PUSHES = 4
"""How many stretches a recording is pushed in by default, the PUSHES env
saying otherwise and PUSH_EVERY over both: a host lost loses at most about
a quarter, for a few more checks and env builds. Hours-long recordings, as
Stand and StandRack's, do better with more, e.g. 8."""


def push_step(push_every: float, argv: list[str], physics: str) -> int:
    """push_every rounded to the nearest whole number of rounds, a round
    being one chunk in each worker, at least one: a stretch ending midway
    through a round leaves the other workers idle while one records a short
    chunk."""
    from mahjong_lab.scripts.record_args import parse_args

    args = parse_args([*argv, "--physics", physics])
    rounds = args.workers * args.chunk
    return max(1, round(push_every / rounds)) * rounds


def recorded(root: Path) -> int:
    info = root / "meta" / "info.json"
    return json.loads(info.read_text())["total_episodes"] if info.exists() else 0


def publish(root: Path, episodes: int, hub_dataset: str, total: int = 0) -> None:
    """Check the dataset's episodes and, with hub_dataset, push it, its card
    saying so while it holds fewer than total, and its
    failed episodes' dataset, if any, to <hub_dataset>_failed; exits 4, 5
    or 6 if that fails."""
    say(f"check {root}: {episodes} episodes")
    if uv_python("src/data/hover_dwell.py", str(root), "--check").returncode:
        sys.exit(4)
    if uv_python("src/data/check_dataset.py", str(root), str(episodes)).returncode:
        sys.exit(5)
    if hub_dataset:
        private = ["--private"] if os.environ.get("HUB_PRIVATE") == "1" else []
        failed = root.with_name(root.name + FAILED)
        for local, repo in ((root, hub_dataset), (failed, hub_dataset + FAILED)):
            if not (local / "meta/info.json").exists():
                continue
            say(f"push {local} to {repo}")
            if uv_python(
                "src/data/push_to_hub.py",
                str(local),
                repo,
                *private,
                *(["--target", str(total)] if total and local == root else []),
            ).returncode:
                sys.exit(6)
        say(f"pushed {episodes} episodes")


def fetch_pushed(root: Path, hub_dataset: str) -> None:
    """Fetch hub_dataset's copy of the dataset at root, and of its failed
    episodes', where there is none here; exits 7 if that fails."""
    failed = root.with_name(root.name + FAILED)
    for local, repo in ((root, hub_dataset), (failed, hub_dataset + FAILED)):
        if not hub_dataset or (local / "meta/info.json").exists():
            continue
        resume = (
            "import sys; from huggingface_hub import HfApi, snapshot_download\n"
            "repo, root = sys.argv[1:3]\n"
            "if 'meta/info.json' in HfApi().list_repo_files(repo, repo_type='dataset'):\n"
            "    snapshot_download(repo, repo_type='dataset', local_dir=root,\n"
            "                      ignore_patterns=['acceptance/*'])\n"
            "    print(f'[rec] resuming from {repo}', flush=True)\n"
        )
        if uv_python("-c", resume, repo, str(local)).returncode:
            sys.exit(7)


def run_record(cmd: list[str]) -> int:
    """Run cmd, record.py, its output here but PhysX's noise; its exit code."""
    with subprocess.Popen(
        cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as run:
        assert run.stdout is not None
        for line in run.stdout:
            if QUIET not in line:
                print(line, end="", flush=True)
    return run.returncode


def record_resuming(
    cmd: list[str], root: Path, retries: int, run=run_record, restore=None
) -> int:
    """Run cmd, record.py, and again each time it crashed (record_args'
    crashed), which resumes after the chunk cut short, until it exits
    otherwise or crashed retries times in a row with no new episode in the
    dataset at root; its last exit code. A crashed conversion may have cut
    the dataset short: restore, if it can, puts back its last pushed copy
    first, else the code is returned."""
    from mahjong_lab.scripts.record_args import CONVERSION_CRASHED, crashed

    stalled = 0
    while True:
        held = recorded(root)
        code = run(cmd)
        say(f"record exited {code}")
        if not crashed(code):
            return code
        if code == CONVERSION_CRASHED and not (restore and restore()):
            return code
        stalled = 0 if recorded(root) > held else stalled + 1
        if stalled > retries:
            say(f"crashed {stalled} times in a row with no new episode: giving up")
            return code
        say(f"crashed; rerunning to resume ({stalled} of {retries} in a row idle)")


def with_episodes(argv: list[str], episodes: int) -> list[str]:
    """argv recording to episodes episodes."""
    out = list(argv)
    out[out.index("--episodes") + 1] = str(episodes)
    return out


def main() -> None:
    record_args = os.environ["RECORD_ARGS"]
    argv = shlex.split(record_args)
    physics = os.environ.get("PHYSICS") or "isaacsim_physx"
    hub_dataset = os.environ.get("HUB_DATASET", "")
    commit(ROOT)
    name = key(policy(record_args), physics, code_hash(ROOT))
    acceptance = accepted(name, hub_dataset)
    if acceptance is None or not acceptance["passed"]:
        if os.environ.get("SKIP_ACCEPTANCE") != "1":
            how = "failed" if acceptance else "found"
            say(f"no passed acceptance {name} {how}: run the accept job with these")
            say("RECORD_ARGS and PHYSICS first, or set SKIP_ACCEPTANCE=1")
            sys.exit(3)
        say(f"SKIP_ACCEPTANCE=1: recording without the acceptance {name}")
    else:
        say(f"accepted: {name}, {acceptance['ended'] or 'exit 0'}")
        # The key leaves the GPU out, as a Stand acceptance ended alike on
        # two GPUs (docs/stand.md); PhysX's contacts may still differ on
        # another, so it is said.
        if acceptance.get("gpu", "").split(",")[0] != gpu().split(",")[0]:
            say(f"accepted on {acceptance.get('gpu')}, recording on {gpu()}")

    root, episodes = dataset_dir(argv, physics)
    if hub_dataset and (why := hub_name_mismatch(hub_dataset, root.name)):
        say(why)
        sys.exit(9)
    fetch_pushed(root, hub_dataset)

    def restore() -> bool:
        if not hub_dataset:
            return False
        say(f"back to {hub_dataset}'s copy, the last checked and pushed")
        for local in (root, root.with_name(root.name + FAILED)):
            shutil.rmtree(local, ignore_errors=True)
        fetch_pushed(root, hub_dataset)
        return True

    asked = int(os.environ.get("PUSH_EVERY") or 0)
    pushes = int(os.environ.get("PUSHES") or PUSHES)
    step = push_step(asked or episodes / pushes, argv, physics)
    if asked and step != asked:
        say(
            f"PUSH_EVERY {asked} rounded to {step}, whole rounds of the workers' chunks"
        )
    elif not asked:
        say(f"pushing every {step} episodes, about 1/{pushes} of {episodes}")
    retries = int(os.environ.get("CRASH_RETRIES") or 3)
    target = recorded(root)
    while target < episodes:
        before = target
        target = min(target + step, episodes)
        say(f"record to {target}")
        cmd = [sys.executable, "-m", "mahjong_lab.scripts.record"]
        cmd += [
            *with_episodes(argv, target),
            "--physics",
            physics,
            "--device",
            os.environ.get("DEVICE") or "cuda:0",
        ]
        code = record_resuming(cmd, root, retries, restore=restore)
        if code:
            # What was recorded before the failure is pushed, not lost with
            # the host; nothing is pushed if nothing was, e.g. when the
            # dataset was recorded otherwise (recording_meta).
            if (n := recorded(root)) > before:
                publish(root, n, hub_dataset, episodes)
            sys.exit(code)
        publish(root, target, hub_dataset, episodes)


if __name__ == "__main__":
    main()
