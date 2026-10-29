"""Acceptance of the stand and rack tasks' scripted policies on the host,
run by cloud/vast/eval_tray.sh as lab.yaml's CMD with HOST=cloud/vast/accept_rack.py,
as accept_tray.py runs the tray task's: each of CONFIGS runs its tool,
mahjong_lab.scripts.run_stand or run_rack, on PhysX, its output to
outputs/eval/NAME/<config>.log. REPO, REVISION and N_ACTION_STEPS are not
used, nor FACES: each config names its task and faces. EPISODES is split
evenly over ENVS environments, unless a config sets its own; {out} in a
config's arguments is outputs/eval/NAME.
A first extra argument --only=CONFIG[,CONFIG] runs only those, a config
named twice running twice, its second log <config>.2.log, as to see
whether a run repeats; then --parallel runs them all at once.
Usage: accept_rack.py REPO REVISION FACES ENVS EPISODES N_ACTION_STEPS NAME
[--only=CONFIG[,CONFIG]] [--parallel] [TOOL_ARG ...], the last added to
every config's."""

import subprocess
import sys
from contextlib import ExitStack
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
    # Two episodes an environment, every step traced, to see where the
    # stood tiles fall over on PhysX.
    "stand_red_trace": (STAND[0], ["--faces", "red", *STAND[1], "--episodes", "2",
                                   "--trace-out", "{out}/stand_red_trace.npz"]),
}  # fmt: skip
"""Each task as the recordings are to run its policy: the mechanisms of
the tray task's best demonstrations, no domain randomization."""

_, _, _, envs, episodes, _, name = sys.argv[1:8]
extra = sys.argv[8:]
runs = list(CONFIGS)
if extra and extra[0].startswith("--only="):
    runs = extra.pop(0).removeprefix("--only=").split(",")
    assert set(runs) <= set(CONFIGS), f"no such config in {runs}"
parallel = bool(extra) and extra[0] == "--parallel"
if parallel:
    extra.pop(0)
out = W / "outputs/eval" / name
out.mkdir(parents=True, exist_ok=True)
per_env = str(int(episodes) // int(envs))
code = 0


def ended(tool: str, run: str, proc: subprocess.Popen) -> None:
    global code
    rc = proc.wait()
    print(f"[eval] {tool} {run} ended with {rc}", flush=True)
    code = code or rc


with ExitStack() as logs:
    started = []
    for i, config in enumerate(runs):
        tool, args = CONFIGS[config]
        n = runs[:i].count(config)
        run = f"{config}.{n + 1}" if n else config
        print(f"[eval] {tool} {run}: {envs} environments x {per_env}", flush=True)
        log = logs.enter_context(open(out / f"{run}.log", "w"))
        proc = subprocess.Popen(
            [sys.executable, "-m", f"mahjong_lab.scripts.{tool}",
             "--physics", "isaacsim_physx", "--device", "cuda:0",
             "--envs", envs, "--episodes", per_env,
             *(a.format(out=out) for a in args), *extra],
            cwd=W, stdout=log, stderr=subprocess.STDOUT,
        )  # fmt: skip
        if parallel:
            started.append((tool, run, proc))
        else:
            ended(tool, run, proc)
    for tool, run, proc in started:
        ended(tool, run, proc)
sys.exit(code)
