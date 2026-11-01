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

    def run(*args, amp="", pretrained=None):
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
