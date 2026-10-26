import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# compare_camera.py, which the script imports, reads the scene's lenses with
# usd-core, a dependency of the script's PEP 723 environment only.
pytest.importorskip("pxr")

_REAL = Path(__file__).parents[1] / "scripts/real"
sys.path.insert(0, str(_REAL))
# A PEP 723 script, not a package module: load it from its path.
_SPEC = importlib.util.spec_from_file_location(
    "rollout_sim_lens", _REAL / "rollout_sim_lens.py"
)
assert _SPEC is not None and _SPEC.loader is not None
rollout_sim_lens = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rollout_sim_lens)

from lerobot.policies.rtc import ActionQueue, LatencyTracker, RTCConfig

CHUNK = torch.arange(20.0).reshape(10, 2)


@pytest.fixture
def step(monkeypatch):
    """patch_rtc's step, with every class it patches restored afterwards."""
    for owner, name in [
        (ActionQueue, "_check_and_resolve_delays"),
        (ActionQueue, "clear"),
        (ActionQueue, "get_left_over"),
        (ActionQueue, "merge"),
        (LatencyTracker, "add"),
        (rollout_sim_lens.RTCInferenceEngine, "reset"),
        (rollout_sim_lens.rtc_inference, "_normalize_prev_actions_length"),
    ]:
        monkeypatch.setattr(owner, name, getattr(owner, name))
    step = rollout_sim_lens.StartSnapStep()
    rollout_sim_lens.patch_rtc(step)
    return step


def plan_and_merge(queue, real_delay, ran=0):
    """One inference: take the leftover, let the arm run ran actions, merge."""
    index_before = queue.get_action_index()
    queue.get_left_over()
    for _ in range(ran):
        queue.get()
    queue.merge(CHUNK, CHUNK, real_delay, index_before)


def test_first_chunk_keeps_every_action(step):
    queue = ActionQueue(RTCConfig(enabled=True))
    step.snap_next = True
    plan_and_merge(queue, real_delay=16)
    assert queue.qsize() == len(CHUNK)
    assert not step.snap_next


@pytest.mark.usefixtures("step")
def test_later_chunk_drops_what_the_arm_ran():
    queue = ActionQueue(RTCConfig(enabled=True))
    plan_and_merge(queue, real_delay=0)
    plan_and_merge(queue, real_delay=4, ran=2)
    assert queue.qsize() == len(CHUNK) - 2
    assert torch.equal(queue.get(), CHUNK[2])


@pytest.mark.usefixtures("step")
def test_chunk_planned_before_a_reset_is_dropped():
    queue = ActionQueue(RTCConfig(enabled=True))
    index_before = queue.get_action_index()
    queue.get_left_over()
    queue.clear()
    queue.merge(CHUNK, CHUNK, 0, index_before)
    assert queue.qsize() == 0


@pytest.mark.usefixtures("step")
def test_drained_queue_leaves_no_prefix():
    queue = ActionQueue(RTCConfig(enabled=True))
    plan_and_merge(queue, real_delay=0)
    while queue.get() is not None:
        pass
    assert queue.get_left_over() is None


@pytest.mark.usefixtures("step")
def test_first_latency_is_left_out():
    tracker = LatencyTracker()
    tracker.add(0.9)
    tracker.add(0.3)
    assert len(tracker) == 1
    assert tracker.max() == pytest.approx(0.3)


def test_short_prefix_holds_its_last_action():
    padded = rollout_sim_lens.hold_last_action(CHUNK[:3], 5)
    assert torch.equal(padded[:3], CHUNK[:3])
    assert torch.equal(padded[3:], CHUNK[2:3].expand(2, -1))
    assert torch.equal(rollout_sim_lens.hold_last_action(CHUNK, 4), CHUNK[:4])
    with pytest.raises(ValueError):
        rollout_sim_lens.hold_last_action(CHUNK[:0], 4)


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


def test_raw_camera_still_has_to_be_named():
    step = lens_step()
    step.maps.pop("gripper_cam")
    with pytest.raises(ValueError):
        step.observation({"front_cam": frame(100), "gripper_cam": frame(200)})
