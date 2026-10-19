"""Acceptance of the rack tasks' scripted policy on the host, run by
vast/eval_tray.sh as lab.yaml's CMD with HOST=vast/accept_rack.py, as
accept_tray.py runs the tray task's: each of CONFIGS runs
env.mahjong.tools.run_rack on PhysX, its output to
outputs/eval/NAME/<config>.log. REPO, REVISION and N_ACTION_STEPS are not
used, nor FACES: each config names its task and faces. EPISODES is split
evenly over ENVS environments.
A first extra argument --only=CONFIG[,CONFIG] runs only those.
Usage: accept_rack.py REPO REVISION FACES ENVS EPISODES N_ACTION_STEPS NAME
[--only=CONFIG[,CONFIG]] [RUN_RACK_ARG ...], the last added to every
config's."""

import subprocess
import sys
from pathlib import Path

W = Path.home() / "sky_workdir"
VARY = ["--start-offset-deg", "5", "--detour", "--vary", "--start-still"]
CONFIGS = {
    "rack_red": ["--task", "rack", "--faces", "red", *VARY],
    "rack_twos": ["--task", "rack", "--faces", "twos", *VARY],
    "stand_rack_red": ["--task", "stand_rack", "--faces", "red", *VARY],
    "stand_rack_twos": ["--task", "stand_rack", "--faces", "twos", *VARY],
}
"""Each rack task as the recordings are to run its policy: the mechanisms
of the tray task's best demonstrations, no domain randomization."""

_, _, _, envs, episodes, _, name = sys.argv[1:8]
extra = sys.argv[8:]
if extra and extra[0].startswith("--only="):
    only = extra.pop(0).removeprefix("--only=").split(",")
    CONFIGS = {k: v for k, v in CONFIGS.items() if k in only}
out = W / "outputs/eval" / name
out.mkdir(parents=True, exist_ok=True)
per_env = str(int(episodes) // int(envs))
code = 0
for config, args in CONFIGS.items():
    print(f"[eval] run_rack {config}: {envs} environments x {per_env}", flush=True)
    with open(out / f"{config}.log", "w") as log:
        rc = subprocess.run(
            [sys.executable, "-m", "env.mahjong.tools.run_rack",
             "--physics", "isaacsim_physx", "--device", "cuda:0",
             "--envs", envs, "--episodes", per_env, *args, *extra],
            cwd=W, stdout=log, stderr=subprocess.STDOUT, check=False,
        ).returncode  # fmt: skip
    print(f"[eval] run_rack {config} ended with {rc}", flush=True)
    code = code or rc
sys.exit(code)
