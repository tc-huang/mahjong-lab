"""The checks before the next tray recording, on one host, run by
cloud/vast/community.sh as cloud/skypilot/isaaclab/lab.yaml's CMD:

1. accept: the scripted policy with everything the next recording may turn
   on, the start held still, the arm's base, front_cam and the tray moved,
   on PhysX (run_tray.py), front_cam's frames kept to look at;
2. each of EVALS: a model evaluated on the first EPISODES of the usual
   layouts with the frames let settle (serve.py --settle-steps), its trace
   keeping each batch's first camera frames, where a reset's leftover tiles
   would show, and dropping the rest.

Outputs go to outputs/eval/NAME/<check>. REPO, REVISION and N_ACTION_STEPS,
which a model's evaluation takes, are not used.
Usage: validate_tray.py REPO REVISION FACES ENVS EPISODES N_ACTION_STEPS NAME
[--only=CHECK[,CHECK]]"""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

W = Path.home() / "sky_workdir"
SETTLE = 10
"""As record.py's --skip-frames, which --start-still holds the arm for."""
MOVES = [
    "--arm-shift-mm", "5", "--arm-turn-deg", "3",
    "--cam-shift-mm", "5", "--cam-turn-deg", "1",
    "--tray-shift-mm", "5", "--tray-turn-deg", "3",
]  # fmt: skip
EVALS = {
    "vary_n10": ("tc-huang/pi05_mahjong_v1_tray07_twos_vary", "step-030000", "10"),
    "vary_n5": ("tc-huang/pi05_mahjong_v1_tray07_twos_vary", "step-030000", "5"),
    "cont_n10": ("tc-huang/pi05_mahjong_v1_tray07_twos_split_cont", "step-030000", "10"),
}  # fmt: skip

_, _, faces, envs, episodes, _, name = sys.argv[1:8]
extra = sys.argv[8:]
only = None
if extra and extra[0].startswith("--only="):
    only = extra.pop(0).removeprefix("--only=").split(",")
out = W / "outputs/eval" / name
out.mkdir(parents=True, exist_ok=True)
code = 0

if only is None or "accept" in only:
    print("[validate] accept", flush=True)
    with open(out / "accept.log", "w") as log:
        rc = subprocess.run(
            [sys.executable, "-m", "mahjong_lab.scripts.run_tray",
             "--physics", "isaacsim_physx", "--device", "cuda:0",
             "--faces", faces, "--envs", "16", "--episodes", "4",
             "--start-offset-deg", "5", "--detour", "--vary",
             "--start-still-steps", str(SETTLE), *MOVES,
             "--frames-out", str(out / "accept_frames.npz")],
            cwd=W, stdout=log, stderr=subprocess.STDOUT, check=False,
        ).returncode  # fmt: skip
    print(f"[validate] accept ended with {rc}", flush=True)
    code = code or rc

for check, (repo, rev, n_steps) in EVALS.items():
    if only is not None and check not in only:
        continue
    run = f"{name}/{check}"
    print(f"[validate] {check}: {repo}@{rev}, n_action_steps {n_steps}", flush=True)
    env = {**os.environ, "REPO": repo, "REV": rev, "FACES": faces, "ENVS": envs,
           "EPISODES": episodes, "N_ACTION_STEPS": n_steps, "NAME": run,
           "SERVE_ARGS": shlex.join(["--settle-steps", str(SETTLE)])}  # fmt: skip
    rc = subprocess.run(
        [sys.executable, str(W / "cloud/jobs/eval.py")], cwd=W, env=env, check=False
    ).returncode
    print(f"[validate] {check} ended with {rc}", flush=True)
    code = code or rc
    for path in sorted((W / "outputs/eval" / run / "trace").glob("batch*.npz")):
        with np.load(path) as z:
            kept = {k: z[k] for k in z.files}
        for camera in ("front_cam", "gripper_cam"):
            kept[camera] = kept[camera][:1]
        np.savez_compressed(path, **kept)
sys.exit(code)
