import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.hover_dwell import (
    KEEP_FRAMES,
    OUTPUT,
    check,
    descents,
    dwell_anchors,
    longest_hold,
    write,
)

OPEN, SHUT, RELEASE = 50.0, 0.0, 20.0


def ramp(a: float, b: float, n: int) -> np.ndarray:
    return np.linspace(a, b, n + 1)[1:]


def episode() -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Actions and states, (frames, 6): an approach, a hover where the arm
    is pushed off and back, the pick's descent and close, a lift and carry,
    a place hover, the place's descent and release. Joint 0 carries the
    arm's moves; the last dimension is the gripper. marks gives where each
    hover starts and the frame each descent starts from, its last."""
    arm, grip, pushed, marks = [], [], [], {}

    def add(values, gripper, off=0.0):
        arm.extend(values)
        grip.extend(np.broadcast_to(gripper, len(values)))
        pushed.extend([off] * len(values))

    add(ramp(0, 10, 20), OPEN)
    marks["hover"] = len(arm)
    add([10.0] * 10, OPEN)
    add([10.0] * 10, OPEN, off=5.0)
    add([10.0] * 10, OPEN)
    marks["pick"] = len(arm) - 1
    add(ramp(10, 20, 10), OPEN)
    add([20.0] * 6, np.linspace(OPEN, SHUT, 6))
    add(ramp(20, 40, 20), SHUT)
    marks["place_hover"] = len(arm)
    add([40.0] * 12, SHUT)
    marks["place"] = len(arm) - 1
    add(ramp(40, 45, 8), SHUT)
    add([45.0] * 6, np.linspace(SHUT, RELEASE, 6))
    actions = np.zeros((len(arm), 6), dtype=np.float32)
    actions[:, 0] = arm
    actions[:, 1:5] = 30.0
    actions[:, 5] = grip
    states = actions.copy()
    states[:, 0] += pushed
    return states, actions, marks


def test_descents_start_where_the_held_hovers_end():
    _, actions, marks = episode()
    assert descents(actions) == [marks["pick"], marks["place"]]


def test_leaves_out_the_wait_at_each_hover_only():
    states, actions, marks = episode()
    dropped = set(dwell_anchors(states, actions).tolist())
    hover, pick = marks["hover"], marks["pick"]
    # At the hover before and after the push, while the descent is far.
    assert set(range(hover, hover + 10)) <= dropped
    assert set(range(hover + 20, pick - KEEP_FRAMES)) <= dropped
    # Pushed off, the state shows it: kept.
    assert not dropped & set(range(hover + 10, hover + 20))
    # The last frames before each descent, and the descents, are kept.
    assert not dropped & set(range(pick - KEEP_FRAMES, pick + 11))
    place_hover, place = marks["place_hover"], marks["place"]
    assert set(range(place_hover, place - KEEP_FRAMES)) <= dropped
    assert not dropped & set(range(place - KEEP_FRAMES, len(actions)))
    # The close and the lift lie far from the place hover: kept.
    assert not dropped & set(range(pick + 11, place_hover - 3))


def test_whole_hover_leaves_out_the_pushed_off_wait_too():
    states, actions, marks = episode()
    dropped = set(dwell_anchors(states, actions, keep=15, whole_hover=True).tolist())
    hover, pick = marks["hover"], marks["pick"]
    # The push, 16 to 25 frames before the descent, waits too long.
    assert set(range(hover, pick - 15)) <= dropped
    assert not dropped & set(range(pick - 15, pick + 11))


def test_an_episode_that_never_closes_keeps_everything():
    states, actions, _ = episode()
    actions[:, 5] = OPEN
    assert len(dwell_anchors(states, actions)) == 0


def test_write_lists_dataset_indices(tmp_path):
    states, actions, _ = episode()
    n = len(actions)
    data = tmp_path / "data" / "chunk-000"
    data.mkdir(parents=True)
    (tmp_path / "meta").mkdir()
    pd.DataFrame(
        {
            "index": np.arange(2 * n),
            "episode_index": np.repeat([0, 1], n),
            "frame_index": np.tile(np.arange(n), 2),
            "observation.state": list(np.concatenate([states, states])),
            "action": list(np.concatenate([actions, actions])),
        }
    ).to_parquet(data / "file-000.parquet")
    counts = write(tmp_path)
    listed = json.loads((tmp_path / "meta" / OUTPUT).read_text())
    one = dwell_anchors(states, actions).tolist()
    assert listed == one + [n + i for i in one]
    assert counts == {
        "frames": 2 * n,
        "episodes": 2,
        "descents": 4,
        "dropped": 2 * len(one),
    }


@pytest.fixture(scope="module")
def train_amp():
    path = Path(__file__).parents[1] / "scripts" / "lerobot_train_amp.py"
    spec = importlib.util.spec_from_file_location("lerobot_train_amp", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sampler_leaves_out_the_dropped_frames(train_amp):
    sampler = train_amp.dropping_sampler({1, 2, 5})([0, 4], [4, 8], shuffle=False)
    assert list(sampler) == [0, 3, 4, 6, 7]
    assert len(sampler) == 5
    shuffled = train_amp.dropping_sampler({1, 2, 5})(
        [0, 4], [4, 8], shuffle=True, seed=3
    )
    assert sorted(shuffled) == [0, 3, 4, 6, 7]


def test_sampler_maps_kept_frames_to_the_selected_episodes(train_amp):
    # Only episode 1 selected: its frames 4 to 7 sit at 0 to 3.
    relative = {4: 0, 5: 1, 6: 2, 7: 3}
    sampler = train_amp.dropping_sampler({5})(
        [0, 4], [4, 8], episode_indices_to_use=[1], absolute_to_relative_idx=relative
    )
    assert list(sampler) == [0, 2, 3]


def test_longest_hold_leaves_out_the_rest_at_the_end():
    _, actions, marks = episode()
    # The approach ends on the hover, held 30 frames more from the
    # approach's last; the release's last pose rests to the end.
    assert longest_hold(actions) == (30, marks["hover"] - 1)
    moving = np.column_stack([np.arange(50.0), np.zeros((50, 5))])
    resting = np.concatenate([moving, np.repeat(moving[-1:], 40, axis=0)])
    assert longest_hold(resting) == (0, 0)


def test_check_reports_the_episodes_that_hold_too_long(tmp_path):
    _, actions, _ = episode()
    moving = np.column_stack([np.arange(60.0), np.zeros((60, 5))]).astype(np.float32)
    data = tmp_path / "data" / "chunk-000"
    data.mkdir(parents=True)
    pd.DataFrame(
        {
            "episode_index": np.repeat([0, 1], [len(actions), len(moving)]),
            "frame_index": np.r_[np.arange(len(actions)), np.arange(len(moving))],
            "action": list(np.concatenate([actions, moving])),
        }
    ).to_parquet(data / "file-000.parquet")
    found = check(tmp_path, limit=10)
    assert found["episodes"] == 2 and found["max"] == 30
    assert found["over"] == [0]
