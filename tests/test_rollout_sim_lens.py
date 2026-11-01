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

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

# The lens loader uses USD only when reading a scene; these tests use raw maps.
pxr = ModuleType("pxr")
pxr.Usd = ModuleType("Usd")
pxr.UsdGeom = ModuleType("UsdGeom")
had_pxr = "pxr" in sys.modules
if not had_pxr:
    sys.modules["pxr"] = pxr

_REAL = Path(__file__).parents[1] / "scripts/real"
sys.path.insert(0, str(_REAL))
_SPEC = importlib.util.spec_from_file_location(
    "rollout_sim_lens", _REAL / "rollout_sim_lens.py"
)
assert _SPEC is not None and _SPEC.loader is not None
rollout_sim_lens = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = rollout_sim_lens
try:
    _SPEC.loader.exec_module(rollout_sim_lens)
finally:
    if not had_pxr:
        del sys.modules["pxr"]
        sys.modules.pop("compare_camera", None)

from lerobot.inference.prediction import _prepare_continuation
from lerobot.policies.rtc import ActionQueue, RTCConfig

CHUNK = torch.arange(20.0).reshape(10, 2)


def test_upstream_first_chunk_does_not_skip_actions():
    queue = ActionQueue(RTCConfig(enabled=True))
    assert queue.merge(CHUNK, CHUNK, 16, queue.get_action_index())
    assert queue.qsize() == len(CHUNK)


def test_upstream_drops_chunk_planned_before_reset():
    queue = ActionQueue(RTCConfig(enabled=True))
    snapshot = queue.snapshot()
    queue.clear()
    assert not queue.merge(CHUNK, CHUNK, 0, snapshot=snapshot)
    assert queue.qsize() == 0


def test_upstream_short_prefix_holds_last_action():
    padded = _prepare_continuation(
        CHUNK[:3],
        None,
        model_action_dim=2,
        horizon=5,
        device="cpu",
        relative_step=None,
        normalizer_step=None,
    )
    assert torch.equal(padded[:3], CHUNK[:3])
    assert torch.equal(padded[3:], CHUNK[2:3].expand(2, -1))


def test_start_snap_tracks_engine_reset_and_first_rtc_action():
    engine = object.__new__(rollout_sim_lens.RTCInferenceEngine)
    engine.reset = lambda: None
    actions = iter((None, CHUNK[0]))
    engine.get_action = lambda obs: next(actions)
    step = rollout_sim_lens.StartSnapStep(start={"shoulder_pan.pos": 0.0})
    rollout_sim_lens.prepare_start_snap(engine, step)
    engine.reset()
    assert step.snap_next and step.hold_snap
    assert engine.get_action({}) is None
    assert step.snap_next
    torch.testing.assert_close(engine.get_action({}), CHUNK[0])
    assert not step.snap_next


def test_return_to_start_reports_success_to_new_strategy_api(monkeypatch):
    monkeypatch.setattr(rollout_sim_lens, "let_go", lambda robot, fps: None)
    monkeypatch.setattr(rollout_sim_lens, "ramp", lambda robot, target, fps: None)
    robot = SimpleNamespace(get_observation=lambda: {"shoulder_pan.pos": 0.0})
    hw = SimpleNamespace(
        robot_wrapper=robot, initial_position={"shoulder_pan.pos": 0.0}
    )
    assert rollout_sim_lens.return_to_initial_position(hw)
    hw.initial_position = None
    assert not rollout_sim_lens.return_to_initial_position(hw)


START = {"shoulder_pan.pos": 0.0, "elbow_flex.pos": 90.0}
WINDOWS = {"shoulder_pan.pos": (-0.03, 0.04), "elbow_flex.pos": (89.0, 91.0)}


def snap_step(**kwargs):
    return rollout_sim_lens.StartSnapStep(
        start=dict(START), windows=dict(WINDOWS), snap_next=True, **kwargs
    )


def test_first_frame_near_the_start_reports_it():
    step = snap_step()
    frame = step.observation({"shoulder_pan.pos": 0.3, "elbow_flex.pos": 90.5})
    assert frame == START
    assert not step.snap_next
    assert step.observation({"shoulder_pan.pos": 0.3, "elbow_flex.pos": 90.5}) != START


def test_first_frame_far_from_the_start_is_left_as_read():
    step = snap_step()
    read = {"shoulder_pan.pos": 2.0, "elbow_flex.pos": 90.0}
    assert step.observation(dict(read)) == read


def test_hold_snap_keeps_snapping():
    step = snap_step(hold_snap=True)
    for _ in range(3):
        assert (
            step.observation({"shoulder_pan.pos": 0.2, "elbow_flex.pos": 90.0}) == START
        )
    assert step.snap_next


def test_without_a_start_frames_pass_as_read():
    step = rollout_sim_lens.StartSnapStep(snap_next=True)
    read = {"shoulder_pan.pos": 0.2}
    assert step.observation(dict(read)) == read


@pytest.mark.parametrize(
    "rest",
    [
        ["--inference.type=rtc", "--policy.path=x"],
        ["--inference.type", "rtc", "--policy.path", "x"],
    ],
)
def test_rollout_arg_reads_either_form(rest):
    assert rollout_sim_lens.rollout_arg(rest, "--inference.type") == "rtc"
    assert rollout_sim_lens.rollout_arg(rest, "--policy.path") == "x"
    assert rollout_sim_lens.rollout_arg(rest, "--strategy.type") is None


def test_lens_raw_names_a_camera_left_as_read():
    options, rest = rollout_sim_lens.parse_args(
        ["--lens", "front_cam=intrinsics.json", "--lens=gripper_cam=raw", "--x=1"]
    )
    assert options.lenses == {
        "front_cam": (Path("intrinsics.json"), False),
        "gripper_cam": None,
    }
    assert rest == ["--x=1"]


@pytest.mark.parametrize("spec", ["gripper_cam=raw,rotate180", "gripper_cam="])
def test_lens_rejects_a_bad_spec(spec):
    with pytest.raises(SystemExit):
        rollout_sim_lens.parse_args(["--lens", spec])


def lens_step():
    """front_cam remapped by a shift of one column, gripper_cam raw."""
    height, width = rollout_sim_lens.HEIGHT, rollout_sim_lens.WIDTH
    map_x, map_y = np.meshgrid(
        np.arange(width, dtype=np.float32) + 1, np.arange(height, dtype=np.float32)
    )
    return rollout_sim_lens.SimLensProcessorStep(
        maps={"front_cam": (map_x, map_y), "gripper_cam": None}
    )


def frame(value):
    image = np.zeros((rollout_sim_lens.HEIGHT, rollout_sim_lens.WIDTH, 3), np.uint8)
    image[:, ::2] = value
    return image


def test_raw_camera_passes_as_read_beside_a_remapped_one():
    raw = frame(200)
    observation = lens_step().observation(
        {"front_cam": frame(100), "gripper_cam": raw, "shoulder_pan.pos": 0.0}
    )
    assert observation["gripper_cam"] is raw
    assert (observation["front_cam"][:, :-1] == frame(100)[:, 1:]).all()


def test_no_lens_leaves_every_camera_as_read():
    options, rest = rollout_sim_lens.parse_args(["--x=1"])
    assert options.lenses == {} and rest == ["--x=1"]
    frame = np.zeros((rollout_sim_lens.HEIGHT, rollout_sim_lens.WIDTH, 3), np.uint8)
    step = rollout_sim_lens.SimLensProcessorStep()
    assert step.observation({"front_cam": frame})["front_cam"] is frame


def test_a_lens_for_a_camera_with_no_frames_stops_the_run():
    step = rollout_sim_lens.SimLensProcessorStep(maps={"front_cam": None})
    with pytest.raises(ValueError, match="--lens for"):
        step.observation({})
