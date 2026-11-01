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

"""The dagger job's run (cloud/jobs/dagger.yaml): collect simulated DAgger
episodes on the tray task with REPO's checkpoint at REV acting and the
scripted policy taking over (mahjong_lab.scripts.dagger), as
archive/cloud/vast/legacy/dagger_tray.py did. Runs in Isaac Lab's environment from the
repository's root.

ENVS environments run EPISODES episodes of FACES from a 5 degree start
offset, the policy acting N_ACTION_STEPS steps of each chunk, the scripted
policy approaching its hovers as the detour recording's does; DAGGER_ARGS
go to dagger.py last. The takeovers' HDF5 files go to ~/dagger/NAME and the
dataset made of them to outputs/eval/NAME/<REPO's name>_dagger[_<REV>]
(mahjong_lab.dataset_names.run_name), beside the logs
(episodes.jsonl, dagger.jsonl, dagger_summary.json) and run.json, the
code's commit (job_common.py), the model, the seed and dagger.py's command
(job_common.py). --seed defaults to
2,000,000, which keeps the layouts apart from the recordings' and the
evaluations'. With HUB_OWNER, the dataset goes to the Hub repo
<HUB_OWNER>/<its name>, public unless HUB_PRIVATE=1, with a card saying
how it ran (job_common.push_run). DEVICE is cuda:0 by default. Exits with
dagger.py's code, 8 if the code's commit is unknown, 10 before it starts
if the model trained on episodes of its --seed (job_common.py), or 11 if
the push fails.
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path

from job_common import (
    ROOT,
    checkpoint,
    commit,
    push_run,
    run_seed,
    seed_overlap,
    stop_on_overlap,
    write_run,
)

from mahjong_lab.dataset_names import run_name


def main() -> None:
    env = os.environ
    sha = commit(ROOT)
    ckpt = checkpoint(env["REPO"], env["REV"])
    out = ROOT / "outputs/eval" / env["NAME"]
    extra = shlex.split(env.get("DAGGER_ARGS", ""))
    if "--seed" not in extra:
        extra += ["--seed", "2000000"]
    cmd = [sys.executable, "-m", "mahjong_lab.scripts.dagger"]
    cmd += ["--faces", env.get("FACES") or "twos"]
    cmd += ["--num-envs", env.get("ENVS") or "14"]
    cmd += ["--n-episodes", env.get("EPISODES") or "84"]
    cmd += ["--start-offset-deg", "5", "--detour", "--lerobot-eval", str(ckpt)]
    cmd += ["--eval-output-dir", str(out)]
    cmd += ["--out", str(Path.home() / "dagger" / env["NAME"])]
    dataset = run_name(
        env["REPO"], env["REV"], "dagger", env.get("N_ACTION_STEPS") or "10"
    )
    cmd += ["--root", str(out / dataset)]
    cmd += [f"--eval-arg=--policy.n_action_steps={env.get('N_ACTION_STEPS') or 10}"]
    cmd += ["--eval-arg=--policy.compile_model=false"]
    cmd += ["--physics", env.get("PHYSICS") or "isaacsim_physx"]
    cmd += ["--device", env.get("DEVICE") or "cuda:0", *extra]
    overlap = seed_overlap(ckpt, run_seed(cmd))
    write_run(out, sha, env["REPO"], env["REV"], cmd, dataset, overlap)
    stop_on_overlap(overlap, run_seed(cmd), f"{env['REPO']}@{env['REV']}", "dagger")
    print(
        f"[dagger] {env['REPO']}@{env['REV']} on {env.get('FACES') or 'twos'} -> {out}",
        flush=True,
    )
    code = subprocess.run(cmd, cwd=ROOT, check=False).returncode
    if code == 0 and env.get("HUB_OWNER") and (out / dataset / "meta").exists():
        code = push_run(out, dataset, env["HUB_OWNER"], env.get("HUB_PRIVATE") == "1")
    sys.exit(code)


if __name__ == "__main__":
    main()
