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

import h5py
import numpy as np
import pytest

# The converter is on the LeRobot side, with pandas: Isaac Lab's environment
# has neither, and the uv environment runs every test here.
pytest.importorskip("lerobot")

from data.isaaclab_to_lerobot import convert, frame_steps, labels, task_of
from mahjong_lab.scripted.intervention import (
    STALL_STEPS,
    TURNED_ABOVE_M,
    TURNED_ACROSS_M,
    WRONG_ABOVE_M,
    WRONG_ACROSS_M,
    DemoWriter,
    Scene,
    Takeover,
    rule,
    turned,
    wrong_tile,
)
from mahjong_lab.tasks.common.spec import OUTCOMES

TILES = np.array([[0.0, 0.0, 0.0155], [0.05, 0.0, 0.0155], [0.0, 0.05, 0.0155]])
TRAY_TOP = 0.016


def scene(grasp, **kwargs) -> Scene:
    values = {
        "grasp": np.asarray(grasp, float),
        "tiles": TILES,
        "lifted": False,
        "held": False,
        "bottom_z": 0.007,
        "to_pocket": 0.2,
        "fits": False,
    }
    values.update(kwargs)
    return Scene(**values)


def test_coming_down_on_another_tile_is_wrong():
    decoy = TILES[1]
    near = decoy + [WRONG_ACROSS_M * 0.6, 0.0, WRONG_ABOVE_M * 0.6]
    assert wrong_tile(scene(near)) == 1
    assert rule(scene(near), 0, TRAY_TOP) == "wrong_tile"


def test_the_target_far_across_or_high_is_not_wrong():
    assert wrong_tile(scene(TILES[0] + [0.0, 0.0, 0.01])) is None
    off = TILES[1] + [WRONG_ACROSS_M * 1.2, 0.0, 0.01]
    assert wrong_tile(scene(off)) is None
    high = TILES[1] + [0.0, 0.0, WRONG_ABOVE_M * 1.2]
    assert wrong_tile(scene(high)) is None


def test_a_lifted_tile_is_never_taken_as_a_wrong_pick_or_a_stall():
    near = TILES[1] + [0.0, 0.0, 0.01]
    assert rule(scene(near, lifted=True), STALL_STEPS, TRAY_TOP) is None


def test_no_pick_by_the_stall_step_is_a_stall():
    up = [0.0, 0.0, 0.2]
    assert rule(scene(up), STALL_STEPS - 1, TRAY_TOP) is None
    assert rule(scene(up), STALL_STEPS, TRAY_TOP) == "stall"


def test_coming_down_on_the_target_a_quarter_turn_off_is_turned():
    over = TILES[0] + [0.0, 0.0, TURNED_ABOVE_M * 0.6]
    for off in (np.radians(80), np.radians(-80), np.radians(100)):
        assert turned(scene(over, jaws_yaw=0.3 + off, target_yaw=0.3))
        assert (
            rule(scene(over, jaws_yaw=0.3 + off, target_yaw=0.3), 0, TRAY_TOP)
            == "turned"
        )


def test_square_either_way_round_is_not_turned():
    over = TILES[0] + [0.0, 0.0, TURNED_ABOVE_M * 0.6]
    for off in (0.0, np.radians(10), np.radians(-30), np.pi, np.pi + np.radians(20)):
        assert not turned(scene(over, jaws_yaw=0.3 + off, target_yaw=0.3))


def test_turned_is_judged_only_coming_down_on_the_target():
    quarter = {"jaws_yaw": np.pi / 2, "target_yaw": 0.0}
    high = TILES[0] + [0.0, 0.0, TURNED_ABOVE_M * 1.2]
    assert not turned(scene(high, **quarter))
    off = TILES[0] + [TURNED_ACROSS_M * 1.2, 0.0, 0.01]
    assert not turned(scene(off, **quarter))
    over = TILES[0] + [0.0, 0.0, 0.01]
    assert rule(scene(over, lifted=True, **quarter), 0, TRAY_TOP) is None


def test_a_wrong_tile_is_judged_before_the_turn():
    near = TILES[1] + [0.0, 0.0, 0.01]
    assert (
        rule(scene(near, jaws_yaw=np.pi / 2, target_yaw=0.0), 0, TRAY_TOP)
        == "wrong_tile"
    )


def test_a_held_tile_coming_down_off_the_pocket_is_misplaced():
    placing = {
        "lifted": True,
        "held": True,
        "to_pocket": 0.004,
        "bottom_z": TRAY_TOP + 0.002,
    }
    up = [0.0, 0.0, 0.2]
    assert rule(scene(up, **placing), 0, TRAY_TOP) == "misplace"
    assert rule(scene(up, **{**placing, "fits": True}), 0, TRAY_TOP) is None
    assert rule(scene(up, **{**placing, "held": False}), 0, TRAY_TOP) is None
    assert rule(scene(up, **{**placing, "to_pocket": 0.05}), 0, TRAY_TOP) is None
    high = {**placing, "bottom_z": TRAY_TOP + 0.02}
    assert rule(scene(up, **high), 0, TRAY_TOP) is None


ENV_ARGS = {
    "sim_args": {"dt": 1 / 120, "decimation": 4, "num_envs": 2},
    "fps": 30,
    "task": None,
    "instructions": ["Pick up the A tile.", "Pick up the B tile."],
    "joint_names": [
        "shoulder_pan", "shoulder_lift", "elbow_flex",
        "wrist_flex", "wrist_roll", "gripper",
    ],
    "joint_range": [[-2.0, 2.0]] * 5 + [[-0.17, 1.7]],
    "cameras": ["front_cam", "gripper_cam"],
}  # fmt: skip


def episode(target: int, steps: int, seed: int) -> Takeover:
    rng = np.random.default_rng(seed)
    taken = Takeover(rule="wrong_tile", step=40, target=target, episode=(7, 1, seed))
    for _ in range(steps):
        taken.add(
            rng.uniform(-0.5, 0.5, 6),
            {c: rng.integers(0, 255, (64, 96, 3)) for c in ENV_ARGS["cameras"]},
            rng.uniform(-0.5, 0.5, 6),
        )
    return taken


def test_the_writer_lays_episodes_out_as_a_recording(tmp_path):
    writer = DemoWriter(tmp_path, "seed7", ENV_ARGS, per_file=2)
    first = episode(1, 5, 0)
    assert writer.write(first) is None
    path = writer.write(episode(0, 3, 1), success=False, outcome="dropped")
    assert path == tmp_path / "seed7_0000.hdf5" and writer.close() is None
    with h5py.File(path) as file:
        data = file["data"]
        assert json.loads(data.attrs["env_args"]) == ENV_ARGS
        demo = data["demo_0"]
        assert demo.attrs["success"] and demo.attrs["takeover_rule"] == "wrong_tile"
        assert list(frame_steps(demo, 1)) == list(range(5))
        np.testing.assert_array_equal(labels(demo)[:], np.stack(first.actions))
        np.testing.assert_array_equal(
            demo["obs/joint_pos"][:], np.stack(first.joint_pos)
        )
        assert demo["obs/front_cam"].shape == (5, 64, 96, 3)
        assert task_of(demo, ENV_ARGS) == "Pick up the B tile."
        assert list(demo["episode"][:]) == [7, 1, 0]
        assert "outcome" not in demo
        assert list(data["demo_1/outcome"][:]) == [OUTCOMES.index("dropped")]
        assert len(data) == 2


def test_the_converter_takes_the_written_episodes(tmp_path):
    writer = DemoWriter(tmp_path / "hdf5", "seed7", ENV_ARGS, per_file=2)
    writer.write(episode(1, 4, 0))
    path = writer.write(episode(0, 6, 1))
    saved = convert([path], "local/dagger_test", tmp_path / "lerobot")
    assert saved == 2
    info = json.loads((tmp_path / "lerobot/meta/info.json").read_text())
    assert info["total_episodes"] == 2 and info["total_frames"] == 10
