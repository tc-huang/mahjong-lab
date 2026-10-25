import importlib.util
import sys
from pathlib import Path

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
