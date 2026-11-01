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

"""The accept job's run (cloud/jobs/accept.yaml): accept the scripted policy
that record.py's RECORD_ARGS run, on PHYSICS, apart from any recording. Runs
in Isaac Lab's environment from the repository's root.

The run_* tool of the task runs ENVS environments of EPISODES episodes each
(policy_options.acceptance): EPISODES counts each environment's, as the
tool's --episodes does. ACCEPT_ARGS go to the tool last, e.g. --trace-out
outputs/accept/trace.npz for run_stand to keep every step and show where a
stood tile falls. Its output goes to outputs/accept/<task>_<faces>_<physics>.log.
Run it twice to see whether the engine repeats itself: PhysX did, on one host
and on another GPU (docs/stand.md). The policy passes if at least ACCEPT_MIN
episodes succeed, by default all but 3, and none pushes a tile; the reach
task's tool, which prints no tally, passes if it exits with 0. DEVICE (cuda:0
by default) runs it elsewhere, e.g. cpu in the CPU image. The matching .json
records the policy, the engine, the code's commit (job_common.py), the GPU and
how the episodes ended. Exits 0 if the policy passed, 3 if not and 8 if the
code's commit is unknown.
"""

import json
import os
import re
import shlex
import subprocess
import sys
import time

from job_common import QUIET, ROOT, commit
from policy_options import acceptance, policy

ACCEPTED = ROOT / "outputs/accept"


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


def main() -> None:
    sha = commit(ROOT)
    p = policy(os.environ["RECORD_ARGS"])
    physics = os.environ.get("PHYSICS") or "isaacsim_physx"
    envs = int(os.environ.get("ENVS") or 16)
    episodes = int(os.environ.get("EPISODES") or 8)
    need = int(os.environ.get("ACCEPT_MIN") or envs * episodes - 3)
    name = f"{p['task']}_{p['faces']}_{physics}"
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
    sys.exit(0 if passed else 3)


if __name__ == "__main__":
    main()
