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

"""Validate material calibration before recording and on camera configs."""

import json

import pytest

from mahjong_lab.scripts.record_args import parse_args


def record_args(path, *flags: str, physics: str = "newton_mjwarp"):
    return parse_args(
        [
            "--physics",
            physics,
            "--faces",
            "red",
            "--episodes",
            "1",
            "--mirabilis-material-albedo-scales",
            str(path),
            *flags,
        ]
    )


def test_material_gains_require_high_or_mac(tmp_path):
    path = tmp_path / "gains.json"
    path.write_text('{"/World/Looks/Tile": 0.5, "Wood": 2}')
    for quality in ("high", "mac"):
        args = record_args(
            path, "--renderer", "mirabilis", "--mirabilis-quality", quality
        )
        assert args.mirabilis_material_albedo_scales == {
            "/World/Looks/Tile": 0.5,
            "Wood": 2.0,
        }
    for flags in ((), ("--renderer", "mirabilis")):
        with pytest.raises(SystemExit):
            record_args(path, *flags)


@pytest.mark.parametrize(
    "contents",
    ["[]", '{"Tile": -1}', '{"Tile": true}', '{"Tile": "1"}', '{"Tile": NaN}'],
)
def test_material_gains_reject_invalid_json_values(tmp_path, contents):
    path = tmp_path / "gains.json"
    path.write_text(contents)
    with pytest.raises(SystemExit):
        record_args(path, "--renderer", "mirabilis", "--mirabilis-quality", "high")


def test_material_gains_reject_missing_file(tmp_path):
    with pytest.raises(SystemExit):
        record_args(
            tmp_path / "missing.json",
            "--renderer",
            "mirabilis",
            "--mirabilis-quality",
            "high",
        )


@pytest.mark.parametrize("task", ["reach", "tray"])
@pytest.mark.parametrize("physics", ["newton_mjwarp", "ovphysx"])
@pytest.mark.parametrize("quality", ["high", "mac"])
def test_material_gains_reach_both_cameras(tmp_path, task, physics, quality):
    pytest.importorskip("isaaclab_mirabilis")
    from mahjong_lab.scripts.record import RecordOptions, create_env_cfg

    path = tmp_path / "gains.json"
    path.write_text(json.dumps({"Tile": 0.75}))
    args = record_args(
        path,
        "--task",
        task,
        "--renderer",
        "mirabilis",
        "--mirabilis-quality",
        quality,
        physics=physics,
    )
    cfg = create_env_cfg(
        args.num_tiles, 1, args.physics, "cpu", 0, RecordOptions.from_args(args)
    )
    assert cfg.scene.front_cam.renderer_cfg.material_albedo_scales == {"Tile": 0.75}
    assert cfg.scene.gripper_cam.renderer_cfg.material_albedo_scales == {"Tile": 0.75}
