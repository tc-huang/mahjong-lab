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

import json
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "train" / "train_lerobot.sh"


@pytest.fixture
def training_command(tmp_path):
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text("{}")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(
        '#!/bin/sh\nprintf "MPS=%s\\n" "$MAHJONG_MPS_TRAINING"\nprintf "%s\\n" "$@"\n'
    )
    uv.chmod(0o755)

    def run(*args, amp="", pretrained=None, extra=None):
        env = dict(os.environ)
        env.update(
            {
                "PATH": f"{bin_dir}:{env['PATH']}",
                "DATASET_ROOT": str(dataset),
                "AMP": amp,
            }
        )
        if pretrained is not None:
            env["PI05_PATH"] = str(pretrained)
        env.update(extra or {})
        result = subprocess.run(
            ["bash", str(SCRIPT), "pi05", *args],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.splitlines()

    return run


def test_bf16_uses_native_lerobot_entry(training_command):
    args = training_command("--policy.device=cuda", amp="bf16")
    assert args[:4] == ["MPS=0", "run", "--no-dev", "lerobot-train"]
    assert "--accelerator.mixed_precision=bf16" in args
    assert "--optimizer.fused=true" in args
    assert "--policy.compile_model=true" in args


def test_mps_uses_mahjong_entry_without_full_compile(training_command):
    args = training_command("--policy.device=mps", amp="bf16")
    assert args[:5] == [
        "MPS=1",
        "run",
        "--no-dev",
        "python",
        "scripts/train/lerobot_train_mahjong.py",
    ]
    assert "--policy.compile_model=false" in args
    assert "--accelerator.mixed_precision=bf16" in args


def test_split_checkpoint_uses_mahjong_entry_without_amp(training_command, tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "policy_preprocessor.json").write_text(
        json.dumps(
            {"steps": [{"registry_name": "split_camera_processor", "config": {}}]}
        )
    )
    args = training_command("--policy.device=cuda", pretrained=checkpoint)
    assert args[:5] == [
        "MPS=0",
        "run",
        "--no-dev",
        "python",
        "scripts/train/lerobot_train_mahjong.py",
    ]
    assert "--accelerator.mixed_precision=bf16" not in args

    plain = tmp_path / "plain"
    plain.mkdir()
    overridden = training_command(
        "--policy.device=cuda",
        f"--policy.pretrained_path={checkpoint}",
        pretrained=plain,
    )
    assert overridden[4] == "scripts/train/lerobot_train_mahjong.py"


def test_print_command_shows_every_argument_and_runs_nothing(training_command):
    lines = training_command(
        "--policy.device=cuda",
        "--policy.gradient_checkpointing=false",
        "--save_freq=6000",
        amp="bf16",
        extra={"PRINT_COMMAND": "1"},
    )
    assert lines[0] == "uv run --no-dev lerobot-train \\"
    assert not any(line.startswith("MPS=") for line in lines)
    shown = {line.strip(" \\") for line in lines[1:]}
    # The presets are shown, and a later value replaces the preset's.
    assert {"--policy.type=pi05", "--batch_size=16", "--save_freq=6000"} <= shown
    assert "--policy.gradient_checkpointing=false" in shown
    assert "--policy.gradient_checkpointing=true" not in shown
    assert "--save_freq=4000" not in shown


def test_resume_replaces_the_presets_with_the_checkpoints_config(training_command):
    lines = training_command(
        extra={"PRINT_COMMAND": "1", "RESUME_FROM": "/x/train_config.json"}
    )
    shown = {line.strip(" \\") for line in lines[1:]}
    assert {"--resume=true", "--config_path=/x/train_config.json"} <= shown
    assert "--policy.type=pi05" not in shown


def test_freezing_the_language_model_uses_the_mahjong_entry(training_command):
    args = training_command(
        "--policy.device=cuda", amp="bf16", extra={"FREEZE_LANGUAGE_MODEL": "1"}
    )
    assert args[:5] == [
        "MPS=0",
        "run",
        "--no-dev",
        "python",
        "scripts/train/lerobot_train_mahjong.py",
    ]
    assert "--accelerator.mixed_precision=bf16" in args


def test_freezing_the_language_model_is_pi05s(tmp_path):
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text("{}")
    env = dict(os.environ) | {
        "DATASET_ROOT": str(dataset),
        "FREEZE_LANGUAGE_MODEL": "1",
        "PRINT_COMMAND": "1",
    }
    done = subprocess.run(
        ["bash", str(SCRIPT), "act"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert done.returncode == 2
    assert "FREEZE_LANGUAGE_MODEL is pi0.5's" in done.stderr
    env |= {"FREEZE_LANGUAGE_MODEL": "yes"}
    done = subprocess.run(
        ["bash", str(SCRIPT), "pi05"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert done.returncode == 2
    assert "expected 0 or 1" in done.stderr


def test_bf16_sets_the_policy_preset_fused_flag(training_command):
    args = training_command("--policy.device=cuda", amp="bf16")
    assert "--policy.optimizer_fused=true" in args
    assert "--policy.optimizer_fused=true" not in training_command(
        "--policy.device=cuda"
    )


def test_several_gpus_launch_lerobot_train_through_torchrun(training_command):
    args = training_command("--policy.device=cuda", amp="bf16", extra={"NUM_GPUS": "4"})
    assert args[:8] == [
        "MPS=0",
        "run",
        "--no-dev",
        "torchrun",
        "--standalone",
        "--nproc-per-node=4",
        "-m",
        "lerobot.scripts.lerobot_train",
    ]


def test_several_gpus_launch_the_mahjong_entry_through_torchrun(training_command):
    args = training_command(
        "--policy.device=cuda",
        amp="bf16",
        extra={"NUM_GPUS": "4", "FREEZE_LANGUAGE_MODEL": "1"},
    )
    assert args[3:7] == [
        "torchrun",
        "--standalone",
        "--nproc-per-node=4",
        "scripts/train/lerobot_train_mahjong.py",
    ]


def test_one_gpu_keeps_a_plain_process(training_command):
    args = training_command("--policy.device=cuda", extra={"NUM_GPUS": "1"})
    assert args[3] == "lerobot-train"


@pytest.mark.parametrize("bad", ["0", "two", "-1", "4.0"])
def test_num_gpus_must_be_a_positive_integer(tmp_path, bad):
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text("{}")
    env = dict(os.environ) | {
        "DATASET_ROOT": str(dataset),
        "PRINT_COMMAND": "1",
        "NUM_GPUS": bad,
    }
    done = subprocess.run(
        ["bash", str(SCRIPT), "pi05"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert done.returncode == 2
    assert "unknown NUM_GPUS" in done.stderr
