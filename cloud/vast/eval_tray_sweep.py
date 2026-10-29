"""Evaluate one revision of a pi0.5 tray model at several n_action_steps on
the host, one after another, run by cloud/vast/community.sh as
cloud/skypilot/isaaclab/lab.yaml's CMD, N_ACTION_STEPS a comma-separated
list: each runs the eval job's cloud/jobs/eval.py into outputs/eval/NAME/nN. Each trace
then keeps the joint states and actions but drops its camera frames, which
are most of its size, so the results come home in minutes.
Usage: eval_tray_sweep.py REPO REVISION FACES ENVS EPISODES N1,N2,... NAME
[SERVE_ARG ...]"""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

W = Path.home() / "sky_workdir"
repo, rev, faces, envs, episodes, steps, name = sys.argv[1:8]
serve_args = sys.argv[8:]
code = 0
for n in steps.split(","):
    run = f"{name}/n{n}"
    print(f"[eval] n_action_steps {n} -> {run}", flush=True)
    env = {**os.environ, "REPO": repo, "REV": rev, "FACES": faces, "ENVS": envs,
           "EPISODES": episodes, "N_ACTION_STEPS": n, "NAME": run,
           "SERVE_ARGS": shlex.join(serve_args)}  # fmt: skip
    rc = subprocess.run(
        [sys.executable, str(W / "cloud/jobs/eval.py")], cwd=W, env=env, check=False
    ).returncode
    code = code or rc
    for path in sorted((W / "outputs/eval" / run / "trace").glob("batch*.npz")):
        with np.load(path) as z:
            kept = {k: z[k] for k in z.files if k not in ("front_cam", "gripper_cam")}
        np.savez_compressed(path, **kept)
sys.exit(code)
