"""The accept job's run (cloud/jobs/accept.yaml): accept the scripted policy
that record.py's RECORD_ARGS run, on PHYSICS, before anything is recorded
with it. Runs in Isaac Lab's environment from the repository's root.

The run_* tool of the task runs ENVS environments of EPISODES episodes each
(policy_options.acceptance): EPISODES counts each environment's, as the
tool's --episodes does, where cloud/vast/legacy's accept scripts split a
total over the environments. ACCEPT_ARGS go to the tool last and leave the
key as it is, e.g. --trace-out outputs/accept/trace.npz for run_stand to
keep every step and show where a stood tile falls. Its output goes to
outputs/accept/<key>.log. Run it twice to see whether the engine repeats
itself: PhysX did, on one host and on another GPU (docs/stand.md). The
policy passes if at least ACCEPT_MIN episodes succeed, by default all but
3, and none pushes a tile; the reach task's tool, which prints no tally,
passes if it exits with 0. DEVICE (cuda:0 by default) runs it elsewhere,
e.g. cpu in the CPU image. outputs/accept/<key>.json records the policy,
the engine, the code's hash and commit (git_commit.py), the GPU and how the
episodes ended, and goes to the Hub dataset HUB_DATASET's acceptance/ too,
where the record job looks for it on another host: <owner>/<the dataset's
name> (mahjong_lab.dataset_names). Exits 0 if the policy passed, 3 if not,
8 if the code's commit is unknown and 9 if HUB_DATASET does not name the
dataset.
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from git_commit import commit
from policy_options import acceptance, code_hash, key, policy

ROOT = Path(__file__).resolve().parents[2]
ACCEPTED = ROOT / "outputs/accept"
QUIET = "Failed to find rigid body at"
"""PhysX tensors warns of every prim that is no rigid body, thousands of
lines at each start, which bury the output."""


def tally(log: str) -> dict[str, int]:
    """How the episodes ended, from the tool's last "ended:" line."""
    lines = [line for line in log.splitlines() if line.startswith("ended:")]
    if not lines:
        return {}
    return {k: int(n) for k, n in re.findall(r"(\w+) (\d+)", lines[-1])}


def gpu() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        ).stdout.strip()  # fmt: skip
    except FileNotFoundError:
        return "no nvidia-smi"


def push(path: Path, repo: str) -> None:
    """path to the Hub dataset repo's acceptance/, from the uv environment."""
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    upload = (
        "import os, sys; from huggingface_hub import HfApi; api = HfApi(); "
        "api.create_repo(sys.argv[2], repo_type='dataset', exist_ok=True,"
        " private=os.environ.get('HUB_PRIVATE') == '1'); "
        "api.upload_file(path_or_fileobj=sys.argv[1], repo_id=sys.argv[2], "
        "repo_type='dataset', path_in_repo='acceptance/' + sys.argv[3])"
    )
    subprocess.run(
        [uv, "run", "--frozen", "--no-dev", "python", "-c", upload, str(path), repo, path.name],
        cwd=ROOT, check=True,
    )  # fmt: skip


def hub_name(record_args: str, physics: str, hub_dataset: str) -> None:
    """Exit with 9 unless hub_dataset is <owner>/<the name of the dataset
    record_args record on physics>, where the record job looks."""
    from mahjong_lab.dataset_names import dataset_name, hub_name_mismatch
    from mahjong_lab.scripts.record_args import parse_args

    # --episodes, which the name leaves out, is the record job's to give.
    argv = [*shlex.split(record_args), "--episodes", "1", "--physics", physics]
    if why := hub_name_mismatch(hub_dataset, dataset_name(parse_args(argv))):
        print(f"[accept] {why}", flush=True)
        sys.exit(9)


def main() -> None:
    sha = commit(ROOT)
    p = policy(os.environ["RECORD_ARGS"])
    physics = os.environ.get("PHYSICS") or "isaacsim_physx"
    if os.environ.get("HUB_DATASET"):
        hub_name(os.environ["RECORD_ARGS"], physics, os.environ["HUB_DATASET"])
    envs = int(os.environ.get("ENVS") or 16)
    episodes = int(os.environ.get("EPISODES") or 8)
    need = int(os.environ.get("ACCEPT_MIN") or envs * episodes - 3)
    code = code_hash(ROOT)
    name = key(p, physics, code)
    ACCEPTED.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", *acceptance(p, envs, episodes)]
    cmd += ["--physics", physics, "--device", os.environ.get("DEVICE") or "cuda:0"]
    cmd += shlex.split(os.environ.get("ACCEPT_ARGS", ""))
    if p["task"] == "tray" and (p["cam_shift_mm"] or p["cam_turn_deg"]):
        # front_cam moving, a frame per environment to look at.
        cmd += ["--frames-out", str(ACCEPTED / f"{name}_frames.npz")]
    print(f"[accept] {name}: {' '.join(cmd[2:])}", flush=True)
    start = time.time()
    lines = []
    with (
        subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as tool,
        (ACCEPTED / f"{name}.log").open("w") as log,
    ):
        assert tool.stdout is not None
        for line in tool.stdout:
            if QUIET not in line:
                log.write(line)
                lines.append(line)
                print(line, end="", flush=True)
    ended = tally("".join(lines))
    if ended:
        passed = ended.get("success", 0) >= need and "pushed" not in ended
    else:
        passed = tool.returncode == 0
    record = {
        "policy": p,
        "physics": physics,
        "code": code,
        "commit": sha,
        "gpu": gpu(),
        "environments": envs,
        "episodes": envs * episodes,
        "ended": ended,
        "exit": tool.returncode,
        "passed": passed,
        "minutes": round((time.time() - start) / 60, 1),
        "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path = ACCEPTED / f"{name}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(
        f"[accept] {'passed' if passed else 'failed'}: {ended or f'exit {tool.returncode}'}"
    )
    if os.environ.get("HUB_DATASET"):
        push(path, os.environ["HUB_DATASET"])
        print(f"[accept] {path.name} in {os.environ['HUB_DATASET']}/acceptance/")
    sys.exit(0 if passed else 3)


if __name__ == "__main__":
    main()
