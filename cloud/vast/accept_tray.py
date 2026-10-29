"""Acceptance of the tray task's scripted policy on the host, run by
cloud/vast/eval_tray.sh as lab.yaml's CMD with HOST=cloud/vast/accept_tray.py: each
of CONFIGS runs mahjong_lab.scripts.run_tray on PhysX, its output to
outputs/eval/NAME/<config>.log. REPO, REVISION and N_ACTION_STEPS, which
eval_tray.sh passes for a model, are not used: the scripted policy reads
the env's state. EPISODES is split evenly over ENVS environments.
A first extra argument --only=CONFIG[,CONFIG] runs only those.
Usage: accept_tray.py REPO REVISION FACES ENVS EPISODES N_ACTION_STEPS NAME
[--only=CONFIG[,CONFIG]] [RUN_TRAY_ARG ...], the last added to every
config's."""

import subprocess
import sys
from pathlib import Path

W = Path.home() / "sky_workdir"
CONFIGS = {
    "vary": ["--start-offset-deg", "5", "--detour", "--vary"],
    "vary_moved": [
        "--start-offset-deg", "5", "--detour", "--vary",
        "--arm-shift-mm", "5", "--arm-turn-deg", "3",
    ],
}  # fmt: skip
"""The varying policy as the next recording is to run it, and with the
arm's base moved as the real arm was found off."""

_, _, faces, envs, episodes, _, name = sys.argv[1:8]
extra = sys.argv[8:]
if extra and extra[0].startswith("--only="):
    only = extra.pop(0).removeprefix("--only=").split(",")
    CONFIGS = {k: v for k, v in CONFIGS.items() if k in only}
out = W / "outputs/eval" / name
out.mkdir(parents=True, exist_ok=True)
per_env = str(int(episodes) // int(envs))
code = 0
for config, args in CONFIGS.items():
    print(f"[eval] run_tray {config}: {envs} environments x {per_env}", flush=True)
    with open(out / f"{config}.log", "w") as log:
        rc = subprocess.run(
            [sys.executable, "-m", "mahjong_lab.scripts.run_tray",
             "--physics", "isaacsim_physx", "--device", "cuda:0",
             "--faces", faces, "--envs", envs, "--episodes", per_env,
             *args, *extra],
            cwd=W, stdout=log, stderr=subprocess.STDOUT, check=False,
        ).returncode  # fmt: skip
    print(f"[eval] run_tray {config} ended with {rc}", flush=True)
    code = code or rc
sys.exit(code)
