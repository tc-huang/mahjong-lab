"""The eval job's run (cloud/jobs/eval.yaml): evaluate REPO's checkpoint at
REV on TASK with lerobot-eval, mahjong_lab.scripts.serve serving the task on
PHYSICS, as cloud/vast/legacy/eval_tray.py did for the tray task. Runs in Isaac
Lab's environment from the repository's root.

ENVS environments run EPISODES episodes of FACES, from a 5 degree start
offset, the policy acting N_ACTION_STEPS steps of each chunk; SERVE_ARGS go
to serve.py last, e.g. --settle-steps 10, or --num-tiles 7 for the reach
task. Everything goes to outputs/eval/NAME: episodes.jsonl, lerobot-eval's
videos and, for the tray task, a trace every 60 steps. RECORD=1 also records
every episode, the failed ones too, in outputs/eval/NAME/episodes
(serve.py --record-dir), for src/data/isaaclab_to_lerobot.py to make a
dataset with each frame's scene. DEVICE is cuda:0 by default. Exits with
serve.py's code.
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from policy_checkpoint import ROOT, checkpoint, evict, policy_type


def main() -> None:
    env = os.environ
    task = env.get("TASK") or "tray"
    ckpt = checkpoint(env["REPO"], env["REV"])
    out = ROOT / "outputs/eval" / env["NAME"]
    cmd = [sys.executable, "-m", "mahjong_lab.scripts.serve", "--task", task]
    cmd += ["--faces", env.get("FACES") or "twos"]
    cmd += ["--num-envs", env.get("ENVS") or "14"]
    cmd += ["--n-episodes", env.get("EPISODES") or "84"]
    cmd += ["--start-offset-deg", "5", "--lerobot-eval", str(ckpt)]
    cmd += ["--eval-output-dir", str(out)]
    cmd += [f"--eval-arg=--policy.n_action_steps={env.get('N_ACTION_STEPS') or 10}"]
    if task == "tray":
        cmd += ["--trace-every", "60"]
    # ACT's config has no compile_model, and lerobot-eval rejects a field it
    # does not know.
    if policy_type(ckpt) != "act":
        cmd += ["--eval-arg=--policy.compile_model=false"]
    if env.get("RECORD") == "1":
        cmd += ["--record-dir", str(out / "episodes")]
    cmd += ["--physics", env.get("PHYSICS") or "isaacsim_physx"]
    cmd += ["--device", env.get("DEVICE") or "cuda:0"]
    cmd += shlex.split(env.get("SERVE_ARGS", ""))
    print(f"[eval] {env['REPO']}@{env['REV']} on {task} -> {out}", flush=True)
    stop = evict(ckpt)
    code = subprocess.run(cmd, cwd=ROOT, check=False).returncode
    stop.set()
    sys.exit(code)


if __name__ == "__main__":
    main()
