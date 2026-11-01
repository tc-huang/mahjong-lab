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

from pathlib import Path

import yaml
from launcher import train_args

JOBS = Path(__file__).parents[1] / "cloud/jobs"


def shown(job: str, overrides: dict[str, str]) -> dict[str, str]:
    """The arguments launch shows for a job, by where each comes from."""
    task = yaml.safe_load((JOBS / f"{job}.yaml").read_text())
    text = train_args.describe(task, {"DATASET_REPO": "o/mahjong_x"} | overrides)
    assert text is not None
    rows = (line.split() for line in text.splitlines()[1:])
    return {row[0]: " ".join(row[1:]) for row in rows}


def test_each_argument_shows_where_it_comes_from():
    rows = shown("train_pi05", {})
    assert rows["--batch_size=16"] == "script"
    assert rows["--num_workers=8"] == "job"
    assert rows["--policy.gradient_checkpointing=false"] == "job (was true)"
    assert rows["--dataset.root=~/datasets/mahjong_x"] == "script"


def test_your_arguments_replace_the_jobs_and_the_scripts():
    rows = shown(
        "train_pi05",
        {"TRAIN_ARGS": "--save_freq=6000 --policy.gradient_checkpointing=true"},
    )
    assert rows["--save_freq=6000"] == "yours (was 4000)"
    assert rows["--policy.gradient_checkpointing=true"] == "yours (was false)"
    assert "--save_freq=4000" not in rows


def test_a_host_is_shown_what_a_gpu_host_runs_not_this_machine():
    rows = shown("train_pi05", {})
    assert "--policy.compile_model=true" in rows


def test_a_resume_shows_the_checkpoints_config_for_the_presets():
    rows = shown("train_pi05", {"RESUME": "1", "RESUME_REPO": "o/r"})
    assert "--resume=true" in rows
    assert "--policy.type=pi05" not in rows


def test_act_shows_its_arguments_too():
    rows = shown("train_act", {})
    assert rows["--policy.type=act"] == "script"
    assert rows["--num_workers=8"] == "job"


def test_a_job_that_does_not_train_shows_none():
    task = yaml.safe_load((JOBS / "eval.yaml").read_text())
    assert train_args.describe(task, {}) is None
