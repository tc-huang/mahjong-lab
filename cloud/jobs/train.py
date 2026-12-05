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

"""The training jobs' setup and run (cloud/jobs/train_*.yaml), in the repository's
uv environment on the host, from its envs:

    python cloud/jobs/train.py {setup|run}

setup fetches what the training needs. DATASET_REPO goes to ~/datasets/$DATASET,
DATASET defaulting to its name, unless it is there already, as on a reused
host. pi0.5 also fetches BASE_REPO at BASE_REVISION to ~/pi05_base, and pads
the prompt its preprocessor makes to 80 tokens, not 200, as a reach prompt with
the state takes about 46. The edit is saved with each checkpoint, so lerobot-eval
and scripts/analysis/instruction_probe.py process alike. GLOBAL_QUANTILES=1
rewrites the dataset's q01 to q99 as those of all its frames
(src/data/global_quantiles.py), as openpi computes them, for a dataset LeRobot
0.6.1 recorded, whose average of each episode's pi0.5's normalization and state
bins clip, or to compare with a training on one; datasets of the pinned LeRobot
need not. SPLIT_FRONT_CAM=1 shows pi0.5 front_cam as two overlapping squares
(src/models/split_camera.py), which the checkpoints carry, or as the older
stretched halves with SPLIT_STRETCH=1; SPLIT_FIT_GRIPPER=1 also shrinks
gripper_cam with antialiasing.
RELATIVE_ACTIONS=1 trains on each arm joint's action minus the state the chunk
starts from, the gripper staying absolute, and rewrites the dataset's stats as
those of such chunks, as the policy is normalized by them; the Hub copy is left
as it is. It takes the place of GLOBAL_QUANTILES, which would overwrite them.
RESUME=1 fetches the newest checkpoint of the resume repo, to carry on from it.
POLICY=fineart_vla trains LeRobot's FineART-VLA, pi0.5 with subtask
prediction, as pi0.5 is trained, from the same base and with the same
options; it needs SUBTASKS=1, which writes the dataset's subtask annotations
(src/data/subtask_annotations.py) into the copy fetched, so the Hub dataset
needs none.

run trains with scripts/train/train_lerobot.sh and TRAIN_DEFAULTS and TRAIN_ARGS,
split on spaces, pushing each checkpoint to HUB_REPO as it is saved
(hub_checkpoints.py), with training_seeds.json, the seeds the training episodes
drew from, which the eval and dagger jobs stay off. pi0.5's pushes also carry
the card, unless HUB_CARD=0 keeps a repo's own, and the notice (train_card.py).
Each saved checkpoint also goes whole to the resume repo, RESUME_REPO or by
default <HUB_REPO>_resume, public unless HUB_PRIVATE=1, so that a host lost or stopped can be carried
on from; RESUME_REPO=none turns that off. Exits with the training's code.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import hub_checkpoints
from job_common import ROOT
from train_card import NOTICE, card

HOME = Path.home()
PI05_FAMILY = ("pi05", "fineart_vla")
"""The policies that train from pi05_base, with its options."""
BASE = HOME / "pi05_base"
FETCH_SECONDS = 900
DOWNLOAD = (
    "import sys; from huggingface_hub import snapshot_download; "
    "snapshot_download(sys.argv[1], repo_type=sys.argv[2], revision=sys.argv[3], "
    "local_dir=sys.argv[4])"
)


RESUME_SECONDS = 3600
# The newest checkpoint of the repo, whole, to the directory; the path of its
# train_config.json goes to ~/resume_config, for the run to resume from.
RESUME_FETCH = """
import sys
from pathlib import Path

from lerobot.common.train_utils import resolve_resume_checkpoint

step = resolve_resume_checkpoint(sys.argv[1], Path(sys.argv[2]))
config = step / "pretrained_model" / "train_config.json"
(Path.home() / "resume_config").write_text(str(config))
print("resuming from", config)
"""
RELATIVE_STATS = """
import sys
from pathlib import Path

from lerobot.datasets.compute_stats import compute_relative_action_stats
from lerobot.datasets.io_utils import write_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo, root = sys.argv[1:3]
dataset = LeRobotDataset(repo, root=Path(root))
stats = dict(dataset.meta.stats)
stats["action"] = compute_relative_action_stats(
    dataset.hf_dataset, dataset.meta.features, chunk_size=50, exclude_joints=["gripper"]
)
write_stats(stats, dataset.root)
"""
"""The stats of relative actions, by chunks of pi0.5's chunk_size, with the
gripper absolute, as LeRobot's use_relative_actions has it. LeRobot's
recompute_stats, which would do this too, fails on our datasets: scene.tile_pose
is an Array2D, and pandas cannot filter that column, as datasets 4.8.5's
PandasArrayExtensionDtype sets _metadata to a string, not a tuple."""


def dataset_of(env) -> str:
    """The dataset's directory under ~/datasets."""
    return env.get("DATASET") or env.get("DATASET_REPO", "").rsplit("/", 1)[-1]


def resume_repo(env) -> str:
    """The private repo that gets each checkpoint whole; empty for none."""
    given = env.get("RESUME_REPO", "")
    if given == "none":
        return ""
    return given or (f"{env['HUB_REPO']}_resume" if env.get("HUB_REPO") else "")


def checks(env) -> None:
    """Exit unless the envs can make a training, here or before renting."""
    if not env.get("DATASET_REPO"):
        sys.exit("Set DATASET_REPO to a Hub dataset")
    # A model is named after what it trained on, for the datasets its runs
    # make to be named after it (mahjong_lab.dataset_names.run_name).
    model = f"{env['POLICY']}_{dataset_of(env)}"
    name = env.get("HUB_REPO", "").rsplit("/", 1)[-1]
    if name and name != model and not name.startswith(f"{model}_"):
        sys.exit(f"HUB_REPO is to be <owner>/{model}[_<variant>]")
    if env.get("RESUME") == "1" and not resume_repo(env):
        sys.exit("RESUME=1 resumes from RESUME_REPO, or <HUB_REPO>_resume: set one")
    if env.get("STOP_AFTER_CHECKPOINT"):
        try:
            stop_after = int(env["STOP_AFTER_CHECKPOINT"])
        except ValueError:
            sys.exit("STOP_AFTER_CHECKPOINT must be a positive checkpoint step")
        if stop_after <= 0 or not resume_repo(env):
            sys.exit("STOP_AFTER_CHECKPOINT requires a positive step and resume repo")
    if env["POLICY"] == "fineart_vla" and env.get("SUBTASKS") != "1":
        sys.exit("FineART-VLA trains on subtask annotations: set SUBTASKS=1")
    if env.get("SUBTASKS") == "1" and env["POLICY"] != "fineart_vla":
        sys.exit("SUBTASKS is FineART-VLA's")
    if env.get("RELATIVE_ACTIONS") == "1":
        if env["POLICY"] not in PI05_FAMILY:
            sys.exit("RELATIVE_ACTIONS is pi0.5's and FineART-VLA's")
        if env.get("GLOBAL_QUANTILES") == "1":
            sys.exit(
                "RELATIVE_ACTIONS and GLOBAL_QUANTILES both write the action stats"
            )


def edit_preprocessor(path: Path) -> None:
    """Pad the prompt of the preprocessor at path to 80 tokens."""
    pipeline = json.loads(path.read_text())
    for step in pipeline["steps"]:
        if step.get("registry_name") == "tokenizer_processor":
            step["config"]["max_length"] = 80
    path.write_text(json.dumps(pipeline, indent=2))


def _run(*cmd: str | Path, timeout: int | None = None, **env: str) -> None:
    """Run cmd from the repository's root; exit if it fails or times out, which
    fails the setup, and the host then stops itself instead of billing on."""
    words = [str(word) for word in cmd]
    try:
        code = subprocess.run(
            words, cwd=ROOT, env=os.environ | env, timeout=timeout, check=False
        ).returncode
    except subprocess.TimeoutExpired:
        sys.exit(f"Took over {timeout} s: {' '.join(words)}")
    if code:
        sys.exit(code)


def fetch(repo: str, kind: str, revision: str, directory: Path) -> None:
    # The hf CLI of huggingface_hub 1.16.1 exits 1 even when it succeeds, so
    # the Python API downloads instead.
    _run(
        sys.executable, "-c", DOWNLOAD, repo, kind, revision, directory,
        timeout=FETCH_SECONDS,
    )  # fmt: skip


def setup(env) -> None:
    if not env.get("GIT_COMMIT"):
        sys.exit("No GIT_COMMIT: launch with cloud/vast/vast.py")
    checks(env)
    pi05 = env["POLICY"] in PI05_FAMILY
    root = HOME / "datasets" / dataset_of(env)
    if pi05:
        fetch(env["BASE_REPO"], "model", env["BASE_REVISION"], BASE)
    if not (root / "meta/info.json").is_file():
        fetch(env["DATASET_REPO"], "dataset", "main", root)
    if env.get("SUBTASKS") == "1":
        _run(
            sys.executable, "src/data/subtask_annotations.py", root,
            "--source-repo", env["DATASET_REPO"], "--source-revision", "main",
            PYTHONPATH="src",
        )  # fmt: skip
    if env.get("RELATIVE_ACTIONS") == "1":
        _run(sys.executable, "-c", RELATIVE_STATS, env["DATASET_REPO"], root)
    if pi05 and env.get("GLOBAL_QUANTILES") == "1":
        _run(sys.executable, "src/data/global_quantiles.py", root, PYTHONPATH="src")
    _run(
        sys.executable, "src/data/training_seeds.py", root, env["DATASET_REPO"],
        "--out", HOME / "training_seeds.json",
    )  # fmt: skip
    if env.get("RESUME") == "1":
        _run(
            sys.executable, "-c", RESUME_FETCH, resume_repo(env), HOME / "resume",
            timeout=RESUME_SECONDS,
        )  # fmt: skip
    if pi05:
        edit_preprocessor(BASE / "policy_preprocessor.json")
        if env.get("SPLIT_FRONT_CAM") == "1":
            options = ["--stretch"] if env.get("SPLIT_STRETCH") == "1" else []
            if env.get("SPLIT_FIT_GRIPPER") == "1":
                options.append("--fit-gripper")
            _run(sys.executable, "-m", "models.split_camera", BASE, *options)


def train_command(env) -> list[str]:
    defaults = env.get("TRAIN_DEFAULTS", "").split()
    given = env.get("TRAIN_ARGS", "").split()
    relative = (
        ["--policy.use_relative_actions=true"]
        if env.get("RELATIVE_ACTIONS") == "1"
        else []
    )
    return [
        "scripts/train/train_lerobot.sh",
        env["POLICY"],
        *relative,
        *defaults,
        *given,
    ]


def open_hub(
    env, job: str, notice: Path | None, api=None
) -> hub_checkpoints.Hub | None:
    """The Hub repo the training pushes to; none without HUB_REPO."""
    if not env.get("HUB_REPO"):
        return None
    return hub_checkpoints.Hub(
        env["HUB_REPO"],
        private=env.get("HUB_PRIVATE") == "1",
        notice=notice,
        api=api,
        attach=(HOME / "training_seeds.json",),
        logs=ROOT / f"outputs/lerobot/{job}/trackio",
        resume_repo=resume_repo(env),
    )


def train_environment(env, home: Path | str, job: str) -> dict[str, str]:
    """What train_lerobot.sh takes of the training job, under home."""
    out = dict(env) | {
        "DATASET_ROOT": f"{home}/datasets/{dataset_of(env)}",
        "DATASET_REPO_ID": env["DATASET_REPO"],
        "JOB_NAME": job,
    }
    if env["POLICY"] in PI05_FAMILY:
        out["PI05_PATH"] = f"{home}/pi05_base"
    return out


def printed_command(env, train_env: dict[str, str]) -> str:
    """The lerobot-train command train_lerobot.sh would run, every argument it
    gets included, the script's presets too."""
    done = subprocess.run(
        train_command(env),
        cwd=ROOT,
        env=train_env | {"PRINT_COMMAND": "1"},
        stdout=subprocess.PIPE,
        text=True,
        check=False,
    )
    if done.returncode:
        sys.exit("train_lerobot.sh refuses these arguments")
    return done.stdout.rstrip("\n")


def run(env) -> int:
    policy, dataset = env["POLICY"], dataset_of(env)
    job = f"{policy}_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}"
    train_env = train_environment(env, HOME, job)
    if env.get("RESUME") == "1":
        train_env["RESUME_FROM"] = (HOME / "resume_config").read_text()
    command = train_command(env)
    card_path = notice = None
    if policy in PI05_FAMILY:
        notice = HOME / "NOTICE"
        notice.write_text(NOTICE)
        if env.get("HUB_CARD") == "1":
            shown = printed_command(env, train_env)
            card_path = HOME / f"README_{job}.md"
            card_path.write_text(card(env, dataset, job, shown))
    gpu_log = None
    if shutil.which("nvidia-smi"):
        (ROOT / "outputs/gpu").mkdir(parents=True, exist_ok=True)
        with (ROOT / f"outputs/gpu/{job}.csv").open("w") as out:
            gpu_log = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                 "--format=csv", "-l", "30"],
                stdout=out,
            )  # fmt: skip
    try:
        return hub_checkpoints.run(
            command,
            ROOT / f"outputs/lerobot/{job}/checkpoints",
            job,
            open_hub(env, job, notice),
            card=card_path,
            cwd=ROOT,
            stop_after_checkpoint=(
                int(env["STOP_AFTER_CHECKPOINT"])
                if env.get("STOP_AFTER_CHECKPOINT")
                else None
            ),
            env=train_env,
        )
    finally:
        if gpu_log is not None:
            gpu_log.terminate()


def main() -> None:
    env = os.environ
    if sys.argv[1:] == ["setup"]:
        setup(env)
    elif sys.argv[1:] == ["run"]:
        sys.exit(run(env))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
