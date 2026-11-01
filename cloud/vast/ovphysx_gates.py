"""The gates of moving the cloud's physics from isaacsim_physx to ovphysx, on
one host, run by cloud/vast/community.sh as
cloud/jobs/lab.yaml's CMD, in Isaac Lab's environment. A
stopgap until cloud/jobs/ holds them as jobs of their own.

In order, each with a time limit, each failing alone:

- G1, the tests: tests/test_mahjong_*.py with --run-sim on ovphysx,
  test_mahjong_feedforward.py among them, which tells whether ovphysx reads
  the arm's joint damping and friction as Newton does (9852f16).
- G3, the renders: capture_scene.py on isaacsim_physx and on ovphysx, the
  tray task and 7 reach tiles of the twos faces, compared by
  src/analysis/compare_renders.py.
- G4, the model: the eval job's evaluation (cloud/jobs/eval.py) of REPO at
  REVISION, as its
  isaacsim_physx evaluation ran, on ovphysx; the extra arguments go to
  serve.py, e.g. --settle-steps 10.
- G2, the scripted policies' acceptance on ovphysx: run_reach as run, and
  run_tray, run_stand and run_rack's two tasks on FACES, as archive/cloud/vast/legacy/record_tray.sh
  accepted them: 16 environments of 8 episodes, a 5 degree start offset.

Everything goes to outputs/eval/NAME: each gate's log, G1's junit.xml, G3's
captures and comparisons, G4's evaluation in g4/, and gates.json, rewritten
as each gate ends: its command, exit code (None if timed out) and minutes,
and, first, the host: its GPU and the [vast] lines that time the setup.
Progress lines start with "[eval] gates:", which community.sh brings home
as it goes. Exits 0 once every gate has had its turn; gates.json says how
each went.

Usage: ovphysx_gates.py REPO REVISION FACES ENVS EPISODES N_ACTION_STEPS NAME
[SERVE_ARG ...]
"""

import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

W = Path.home() / "sky_workdir"
repo, rev, faces, envs, episodes, n_steps, name = sys.argv[1:8]
serve_args = sys.argv[8:]
out = W / "outputs/eval" / name
out.mkdir(parents=True, exist_ok=True)
py = sys.executable
uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
gpu = ["--device", "cuda:0"]
accept = ["--envs", "16", "--episodes", "8", "--start-offset-deg", "5"]
results: dict = {}


def say(line: str) -> None:
    print(f"[eval] gates: {line}", flush=True)


def save() -> None:
    (out / "gates.json").write_text(json.dumps(results, indent=2) + "\n")


def gate(key: str, cmd: list[str], minutes: float, env: dict | None = None) -> None:
    """Run cmd from the repository, its output to key.log, for at most
    minutes, and keep how it went in gates.json."""
    say(f"{key} start")
    start = time.time()
    with (out / f"{key}.log").open("w") as log:
        try:
            code = subprocess.run(
                cmd,
                cwd=W,
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=minutes * 60,
                env={**os.environ, **(env or {})},
            ).returncode
        except subprocess.TimeoutExpired:
            code = None
    took = (time.time() - start) / 60
    results[key] = {"cmd": cmd, "exit": code, "minutes": round(took, 1)}
    save()
    say(f"{key} exit {code} after {took:.1f} min")


def host() -> dict:
    query = "--query-gpu=name,memory.total,driver_version"
    try:
        smi = subprocess.run(
            ["nvidia-smi", query, "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except FileNotFoundError:
        smi = "no nvidia-smi"
    log = Path.home() / "train.log"
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    return {"gpu": smi, "vast": [line for line in lines if line.startswith("[vast]")]}


results["host"] = host()
save()

subprocess.run(
    [uv, "pip", "install", "-q", "--python", py, "pytest==9.1.1"], check=False
)
tests = sorted(glob.glob(str(W / "tests/test_mahjong_*.py")))
gate(
    "g1_tests",
    [py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--run-sim",
     "--physics", "ovphysx", *gpu, f"--junitxml={out / 'g1_junit.xml'}", *tests],
    75,
)  # fmt: skip

scenes = {
    "tray": ["--task", "tray", "--faces", faces],
    "reach": ["--task", "reach", "--num-tiles", "7", "--faces", faces],
}
for scene, flags in scenes.items():
    for physics in ("isaacsim_physx", "ovphysx"):
        gate(
            f"g3_capture_{scene}_{physics}",
            [py, "-m", "mahjong_lab.scripts.capture_scene", *flags,
             "--num-envs", "16", "--resets", "4",
             "--out", str(out / f"g3_{scene}_{physics}.npz"),
             "--physics", physics, *gpu],
            20,
        )  # fmt: skip
    gate(
        f"g3_compare_{scene}",
        [uv, "run", "--frozen", "--no-dev", "python", "-m", "analysis.compare_renders",
         str(out / f"g3_{scene}_isaacsim_physx.npz"), str(out / f"g3_{scene}_ovphysx.npz"),
         "--out", str(out / f"g3_compare_{scene}")],
        10,
        env={"PYTHONPATH": str(W / "src")},
    )  # fmt: skip

gate(
    "g4_eval",
    [py, "cloud/jobs/eval.py"],
    90,
    env={"REPO": repo, "REV": rev, "FACES": faces, "ENVS": envs, "EPISODES": episodes,
         "N_ACTION_STEPS": n_steps, "NAME": f"{name}/g4",
         "SERVE_ARGS": shlex.join(serve_args), "PHYSICS": "ovphysx"},
)  # fmt: skip

ovphysx = ["--physics", "ovphysx", *gpu]
gate("g2_reach", [py, "-m", "mahjong_lab.scripts.run_reach", *ovphysx], 45)
for task, script, extra, minutes in (
    ("tray", "run_tray", [], 60),
    ("stand", "run_stand", [], 60),
    ("rack", "run_rack", ["--task", "rack"], 60),
    ("stand_rack", "run_rack", ["--task", "stand_rack"], 100),
):
    gate(
        f"g2_{task}",
        [py, "-m", f"mahjong_lab.scripts.{script}", *extra, "--faces", faces,
         *accept, *ovphysx],
        minutes,
    )  # fmt: skip

say("all gates ran; see gates.json")
