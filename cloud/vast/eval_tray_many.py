"""Evaluate several pi0.5 tray models from the Hub on one host, one after
another, run by cloud/vast/eval_tray.sh as lab.yaml's CMD with
HOST=cloud/vast/eval_tray_many.py and REPO a comma-separated list of
REPO@REVISION: each runs cloud/vast/eval_tray.py into
outputs/eval/NAME/<repo's name>_<revision>, its trace keeping each batch's
first camera frames and dropping the rest, so the results come home in
minutes. REVISION, which eval_tray.sh passes, is not used.
Usage: eval_tray_many.py REPO@REV[,REPO@REV] REVISION FACES ENVS EPISODES
N_ACTION_STEPS NAME [SERVE_ARG ...]"""

import subprocess
import sys
from pathlib import Path

import numpy as np

W = Path.home() / "sky_workdir"
models, _, faces, envs, episodes, n_steps, name = sys.argv[1:8]
serve_args = sys.argv[8:]
code = 0
for model in models.split(","):
    repo, rev = model.split("@")
    run = f"{name}/{repo.split('/')[1]}_{rev}"
    print(f"[eval] {repo}@{rev} -> {run}", flush=True)
    rc = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("eval_tray.py")),
         repo, rev, faces, envs, episodes, n_steps, run, *serve_args],
        cwd=W, check=False,
    ).returncode  # fmt: skip
    print(f"[eval] {repo}@{rev} ended with {rc}", flush=True)
    code = code or rc
    for path in sorted((W / "outputs/eval" / run / "trace").glob("batch*.npz")):
        with np.load(path) as z:
            kept = {k: z[k] for k in z.files}
        for camera in ("front_cam", "gripper_cam"):
            kept[camera] = kept[camera][:1]
        np.savez_compressed(path, **kept)
sys.exit(code)
