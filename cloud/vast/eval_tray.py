"""Evaluate a revision of a pi0.5 or ACT tray model from the Hub on the
host, run by cloud/vast/eval_tray.sh as lab.yaml's CMD, in Isaac Lab's environment: the
checkpoint is downloaded into the repository's outputs/hub, its page cache
dropped as it loads (Ray's memory monitor counts it), and serve.py
evaluates it with lerobot-eval, a trace every 60 steps.
Usage: eval_tray.py REPO REVISION FACES ENVS EPISODES N_ACTION_STEPS NAME
[SERVE_ARG ...], the last passed on to serve.py (e.g. --target-radius 0.25,
or --task rack for a rack model, as it comes after --task tray)."""

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

W = Path.home() / "sky_workdir"
repo, rev, faces, envs, episodes, n_steps, name = sys.argv[1:8]
serve_args = sys.argv[8:]
ckpt = W / "outputs/hub" / repo.split("/")[1] / rev
# lab.yaml's setup puts uv in ~/.local/bin, where a base image may have it
# elsewhere already.
uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")


def evict(stop: threading.Event) -> None:
    while not stop.is_set():
        for path in ckpt.glob("*.safetensors"):
            try:
                fd = os.open(path, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)  # type: ignore[attr-defined]
                os.close(fd)
            except OSError:
                pass
        stop.wait(5)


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
# ACT's config has no compile_model, and lerobot-eval rejects a field it
# does not know.
policy = json.loads((ckpt / "config.json").read_text())["type"]
compile_off = [] if policy == "act" else ["--eval-arg=--policy.compile_model=false"]
stop = threading.Event()
threading.Thread(target=evict, args=(stop,), daemon=True).start()
out = W / "outputs/eval" / name
print(f"[eval] {repo}@{rev} on {faces} -> {out} {' '.join(serve_args)}", flush=True)
code = subprocess.run(
    [sys.executable, "-m", "mahjong_lab.scripts.serve", "--task", "tray",
     "--faces", faces, "--num-envs", envs, "--n-episodes", episodes,
     "--start-offset-deg", "5", "--lerobot-eval", str(ckpt),
     "--eval-output-dir", str(out), "--trace-every", "60",
     f"--eval-arg=--policy.n_action_steps={n_steps}", *compile_off,
     "--physics", "isaacsim_physx", "--device", "cuda:0", *serve_args],
    cwd=W, check=False,
).returncode  # fmt: skip
stop.set()
sys.exit(code)
