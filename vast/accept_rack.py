"""Acceptance of the stand and rack tasks' scripted policies on the host,
run by vast/eval_tray.sh as lab.yaml's CMD with HOST=vast/accept_rack.py,
as accept_tray.py runs the tray task's: each of CONFIGS runs its tool,
env.mahjong.tools.run_stand or run_rack, on PhysX, its output to
outputs/eval/NAME/<config>.log. REPO, REVISION and N_ACTION_STEPS are not
used, nor FACES: each config names its task and faces. EPISODES is split
evenly over ENVS environments.
A first extra argument --only=CONFIG[,CONFIG] runs only those.
Usage: accept_rack.py REPO REVISION FACES ENVS EPISODES N_ACTION_STEPS NAME
[--only=CONFIG[,CONFIG]] [TOOL_ARG ...], the last added to every
config's."""

import subprocess
import sys
from pathlib import Path

W = Path.home() / "sky_workdir"
VARY = ["--start-offset-deg", "5", "--detour", "--vary"]
STAND = ("run_stand", [*VARY, "--start-still-steps", "10"])
RACK = ("run_rack", [*VARY, "--start-still"])
CONFIGS = {
    "stand_red": (STAND[0], ["--faces", "red", *STAND[1]]),
    "stand_twos": (STAND[0], ["--faces", "twos", *STAND[1]]),
    "rack_red": (RACK[0], ["--task", "rack", "--faces", "red", *RACK[1]]),
    "rack_twos": (RACK[0], ["--task", "rack", "--faces", "twos", *RACK[1]]),
    "stand_rack_red": (RACK[0], ["--task", "stand_rack", "--faces", "red", *RACK[1]]),
    "stand_rack_twos": (RACK[0], ["--task", "stand_rack", "--faces", "twos", *RACK[1]]),
}  # fmt: skip
"""Each task as the recordings are to run its policy: the mechanisms of
the tray task's best demonstrations, no domain randomization."""

_, _, _, envs, episodes, _, name = sys.argv[1:8]
extra = sys.argv[8:]
if extra and extra[0].startswith("--only="):
    only = extra.pop(0).removeprefix("--only=").split(",")
    CONFIGS = {k: v for k, v in CONFIGS.items() if k in only}
out = W / "outputs/eval" / name
out.mkdir(parents=True, exist_ok=True)
per_env = str(int(episodes) // int(envs))
code = 0
for config, (tool, args) in CONFIGS.items():
    print(f"[eval] {tool} {config}: {envs} environments x {per_env}", flush=True)
    with open(out / f"{config}.log", "w") as log:
        rc = subprocess.run(
            [sys.executable, "-m", f"env.mahjong.tools.{tool}",
             "--physics", "isaacsim_physx", "--device", "cuda:0",
             "--envs", envs, "--episodes", per_env, *args, *extra],
            cwd=W, stdout=log, stderr=subprocess.STDOUT, check=False,
        ).returncode  # fmt: skip
    print(f"[eval] {tool} {config} ended with {rc}", flush=True)
    code = code or rc
sys.exit(code)
