# Copyright 2026 HUANG TZU-CHUN
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The eval job's run (cloud/jobs/eval.yaml): evaluate Hub checkpoints on
TASK with lerobot-eval, mahjong_lab.scripts.serve serving the task on
PHYSICS, as archive/cloud/vast/legacy/eval_tray.py did for the tray task. Runs in
Isaac Lab's environment from the repository's root.

REPO is one model repo, at REV, or a comma-separated list of REPO@REVISION,
and N_ACTION_STEPS one number or a comma-separated list: each model at
each number of steps is one evaluation, run one after another, as
archive/cloud/vast/legacy/eval_tray_many.py and eval_tray_sweep.py ran them. ENVS
environments run EPISODES episodes of FACES, from a 5 degree start offset;
SERVE_ARGS go to serve.py last, e.g. --settle-steps 10, or --num-tiles 7
for the reach task. One evaluation goes to outputs/eval/NAME, and more to
NAME/<repo's name>_<revision> for each model and n<N> for each number of
steps: episodes.jsonl, lerobot-eval's videos and, for the tray task, a trace
every 60 steps, and run.json, the code's commit (job_common.py), the
model, the seed and serve.py's command (job_common.py).
TRACE=first keeps each traced batch's first camera frames
only, where a reset's leftover tiles show, and TRACE=none none, the joints
and actions staying either way: the frames are most of a trace, and the
results then come home in minutes. RECORD=1 also records every episode,
the failed ones too, in <the evaluation's directory>/episodes (serve.py
--record-dir), for src/data/isaaclab_to_lerobot.py to make a dataset with
each frame's scene, named
<REPO's name>_eval[_<REV>][_chunkexec<N_ACTION_STEPS>] (run.json's
dataset, mahjong_lab.dataset_names.run_name). The job makes it once the
evaluation ends, failed episodes too and how each ended in its
meta/outcomes.jsonl, at <the evaluation's directory>/<that name> and,
with HUB_OWNER, pushes it to the Hub repo <HUB_OWNER>/<that name>,
public unless HUB_PRIVATE=1, with a card saying how it ran
(job_common.publish_run). DEVICE is cuda:0 by default. Exits with the
first failed evaluation's code, after running them all, 8 before any if
the code's commit is unknown, 10 before an evaluation whose seed the
model trained on (job_common.py), the others after it left unrun, or 11
for an evaluation whose recorded episodes were not made a dataset or not
pushed.
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
from job_common import (
    ROOT,
    checkpoint,
    commit,
    evict,
    policy_type,
    publish_run,
    run_seed,
    seed_overlap,
    stop_on_overlap,
    write_run,
)

from mahjong_lab.dataset_names import run_name

CAMERAS = ("front_cam", "gripper_cam")
EVAL_SEED = 1_000_000
"""serve.py's default --seed, given whenever SERVE_ARGS gives none, for
run.json to name it."""


def runs(env) -> list[tuple[str, str, str, str]]:
    """(repo, revision, steps, name) of each evaluation env asks for."""
    models = [m.split("@") if "@" in m else (m, env.get("REV") or "main")
              for m in env["REPO"].split(",")]  # fmt: skip
    steps = (env.get("N_ACTION_STEPS") or "10").split(",")
    out = []
    for repo, rev in models:
        for n in steps:
            parts = [env["NAME"]]
            if len(models) > 1:
                parts.append(f"{repo.split('/')[-1]}_{rev}")
            if len(steps) > 1:
                parts.append(f"n{n}")
            out.append((repo, rev, n, "/".join(parts)))
    return out


def trim(trace_dir: Path, keep: str) -> None:
    """Keep each batch's first camera frames (first) or none (none)."""
    if keep == "all":
        return
    for path in sorted(trace_dir.glob("batch*.npz")):
        with np.load(path) as z:
            kept = {k: z[k] for k in z.files}
        for camera in CAMERAS:
            if camera in kept:
                if keep == "first":
                    kept[camera] = kept[camera][:1]
                else:
                    del kept[camera]
        np.savez_compressed(path, **kept)


def evaluate(env, repo: str, rev: str, steps: str, name: str, sha: str) -> int:
    task = env.get("TASK") or "tray"
    ckpt = checkpoint(repo, rev)
    out = ROOT / "outputs/eval" / name
    cmd = [sys.executable, "-m", "mahjong_lab.scripts.serve", "--task", task]
    cmd += ["--faces", env.get("FACES") or "twos"]
    cmd += ["--num-envs", env.get("ENVS") or "14"]
    cmd += ["--n-episodes", env.get("EPISODES") or "84"]
    cmd += ["--start-offset-deg", "5", "--lerobot-eval", str(ckpt)]
    cmd += ["--eval-output-dir", str(out)]
    cmd += [f"--eval-arg=--policy.n_action_steps={steps}"]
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
    serve_args = shlex.split(env.get("SERVE_ARGS", ""))
    if "--seed" not in serve_args:
        cmd += ["--seed", str(EVAL_SEED)]
    cmd += serve_args
    record = env.get("RECORD") == "1"
    dataset = run_name(repo, rev, "eval", steps) if record else None
    overlap = seed_overlap(ckpt, run_seed(cmd))
    write_run(out, sha, repo, rev, cmd, dataset, overlap)
    stop_on_overlap(overlap, run_seed(cmd), f"{repo}@{rev}", "eval")
    print(
        f"[eval] {repo}@{rev}, n_action_steps {steps}, on {task} -> {out}", flush=True
    )
    stop = evict(ckpt)
    code = subprocess.run(cmd, cwd=ROOT, check=False).returncode
    stop.set()
    trim(out / "trace", env.get("TRACE") or "all")
    print(f"[eval] {repo}@{rev}, n_action_steps {steps} ended with {code}", flush=True)
    if record and dataset and code == 0:
        code = publish_run(
            out, dataset, env.get("HUB_OWNER", ""), env.get("HUB_PRIVATE") == "1"
        )
    return code


def main() -> None:
    env = os.environ
    if (env.get("TRACE") or "all") not in ("all", "first", "none"):
        sys.exit("TRACE is all, first or none")
    sha = commit(ROOT)
    code = 0
    for repo, rev, steps, name in runs(env):
        rc = evaluate(env, repo, rev, steps, name, sha)
        code = code or rc
    sys.exit(code)


if __name__ == "__main__":
    main()
