"""Evaluate one revision of a pi0.5 tray model at several n_action_steps on
the host, one after another, run by cloud/vast/eval_tray.sh as lab.yaml's CMD
with HOST=cloud/vast/eval_tray_sweep.py and N_ACTION_STEPS a comma-separated
list: each runs cloud/vast/eval_tray.py into outputs/eval/NAME/nN. Each trace
then keeps the joint states and actions but drops its camera frames, which
are most of its size, so the results come home in minutes.
Usage: eval_tray_sweep.py REPO REVISION FACES ENVS EPISODES N1,N2,... NAME
[SERVE_ARG ...]"""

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
    rc = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("eval_tray.py")),
         repo, rev, faces, envs, episodes, n, run, *serve_args],
        cwd=W, check=False,
    ).returncode  # fmt: skip
    code = code or rc
    for path in sorted((W / "outputs/eval" / run / "trace").glob("batch*.npz")):
        with np.load(path) as z:
            kept = {k: z[k] for k in z.files if k not in ("front_cam", "gripper_cam")}
        np.savez_compressed(path, **kept)
sys.exit(code)
