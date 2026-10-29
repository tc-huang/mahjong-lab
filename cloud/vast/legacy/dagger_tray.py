"""Collect simulated DAgger episodes on the tray task on the host, with a
pi0.5 tray model from the Hub acting, run by cloud/vast/eval_tray.sh as lab.yaml's
CMD (HOST=cloud/vast/dagger_tray.py), in Isaac Lab's environment: the checkpoint
is downloaded into the repository's outputs/hub as eval_tray.py does, and
mahjong_lab.scripts.dagger serves the task, its takeovers' HDF5 files in
~/dagger/NAME and, converted as each fills, the LeRobot dataset in
outputs/eval/NAME/lerobot, beside its logs (episodes.jsonl, dagger.jsonl,
dagger_summary.json), so that eval_tray.sh brings them home together. The
scripted policy approaches its hovers as the detour recording's does.
Usage: dagger_tray.py REPO REVISION FACES ENVS EPISODES N_ACTION_STEPS NAME
[DAGGER_ARG ...], the last passed on to mahjong_lab.scripts.dagger; --seed,
which keeps the layouts apart from the recordings' and the evaluations',
defaults to 2,000,000."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

W = Path.home() / "sky_workdir"
repo, rev, faces, envs, episodes, n_steps, name = sys.argv[1:8]
extra = sys.argv[8:]
if "--seed" not in extra:
    extra += ["--seed", "2000000"]
ckpt = W / "outputs/hub" / repo.split("/")[1] / rev
uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
DOWNLOAD = (
    "import sys; from huggingface_hub import snapshot_download; "
    "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])"
)
if not (ckpt / "config.json").exists():
    subprocess.run(
        [
            uv,
            "run",
            "--frozen",
            "--no-dev",
            "python",
            "-c",
            DOWNLOAD,
            repo,
            rev,
            str(ckpt),
        ],
        cwd=W,
        env=os.environ,
        check=True,
    )
out = W / "outputs/eval" / name
print(f"[dagger] {repo}@{rev} on {faces} -> {out} {' '.join(extra)}", flush=True)
code = subprocess.run(
    [sys.executable, "-m", "mahjong_lab.scripts.dagger", "--faces", faces,
     "--num-envs", envs, "--n-episodes", episodes, "--start-offset-deg", "5",
     "--detour", "--lerobot-eval", str(ckpt), "--eval-output-dir", str(out),
     "--out", str(Path.home() / "dagger" / name), "--root", str(out / "lerobot"),
     f"--eval-arg=--policy.n_action_steps={n_steps}",
     "--eval-arg=--policy.compile_model=false",
     "--physics", "isaacsim_physx", "--device", "cuda:0", *extra],
    cwd=W, check=False,
).returncode  # fmt: skip
sys.exit(code)
