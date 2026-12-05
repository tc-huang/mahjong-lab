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

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from lerobot.datasets.language_render import active_at
from lerobot.utils.constants import LANGUAGE_EVENTS, LANGUAGE_PERSISTENT

from data.subtask_annotations import (
    SIDECAR,
    SUBTASKS,
    annotate,
    events,
    holds,
    lift,
    tile_name,
)
from data.subtask_stages import SubtaskTracker, up_tilt_deg

OPEN, SHUT, FLOOR, RAISED = 27.9, 0.5, 0.01, 0.05
TASKS = ["Put the Two Dots tile in the rack.", "Put the Red Dragon tile in the rack."]


def episode(frames: int, closes: list[tuple[int, int]]):
    """A commanded gripper shut over each [start, end) of closes, and a
    target height that rises from the 5th frame of each hold to 5 frames
    before its end."""
    gripper = np.full(frames, OPEN, np.float32)
    height = np.full(frames, FLOOR, np.float32)
    for start, end in closes:
        gripper[start:end] = SHUT
        height[start + 5 : end - 5] = RAISED
    return gripper, height


# Two holds (the direct route), then four (two regrasps at the stand spot).
EPISODES = [
    (100, [(10, 50), (60, 90)], 0),
    (120, [(10, 40), (45, 55), (60, 70), (80, 110)], 1),
]


def write_dataset(root, episodes):
    data = root / "data" / "chunk-000"
    data.mkdir(parents=True)
    rows = []
    for index, (frames, closes, task) in enumerate(episodes):
        gripper, height = episode(frames, closes)
        for i in range(frames):
            pose = np.zeros((7, 7), np.float32)
            pose[:, 6] = 1.0
            pose[0, 2] = height[i]
            action = np.zeros(6, np.float32)
            action[5] = gripper[i]
            rows.append(
                {
                    "action": action.tolist(),
                    "scene.tile_pose": pose.tolist(),
                    "timestamp": np.float32(i / 30),
                    "frame_index": i,
                    "episode_index": index,
                    "index": len(rows),
                    "task_index": task,
                }
            )
    table = pa.Table.from_pylist(
        rows,
        schema=pa.schema(
            [
                ("action", pa.list_(pa.float32(), 6)),
                ("scene.tile_pose", pa.list_(pa.list_(pa.float32()))),
                ("timestamp", pa.float32()),
                ("frame_index", pa.int64()),
                ("episode_index", pa.int64()),
                ("index", pa.int64()),
                ("task_index", pa.int64()),
            ]
        ),
    )
    pq.write_table(table, data / "file-000.parquet")
    meta = root / "meta"
    meta.mkdir()
    pd.DataFrame(
        {"task_index": range(len(TASKS))}, index=pd.Index(TASKS, name="task")
    ).to_parquet(meta / "tasks.parquet")
    features = {
        "action": {"dtype": "float32", "shape": [6], "names": None},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
    }
    info = {"codebase_version": "v3.0", "fps": 30, "features": features}
    (meta / "info.json").write_text(json.dumps(info))


@pytest.fixture
def dataset(tmp_path):
    write_dataset(tmp_path, EPISODES)
    return tmp_path


def test_holds_finds_runs_including_one_to_the_end():
    gripper = np.array([0, 0, 28, 28, 1, 28, 0.5, 0.5], np.float32)
    assert holds(gripper) == [(0, 2), (4, 5), (6, 8)]
    assert holds(np.full(4, OPEN)) == []


def test_lift_measures_from_the_start_of_the_hold():
    height = np.array([0.1, 0.2, 0.2, 0.21, 0.23, 0.3])
    assert lift(height, 1) == 4
    assert lift(height, 1, rise=0.5) is None


def test_events_take_stand_and_rack_spans_from_the_last_two_holds():
    found = events(*episode(120, [(10, 40), (45, 55), (60, 70), (80, 110)]))
    assert found.starts() == (0, 15, 70, 85, 110)
    assert len(found.holds) == 4


@pytest.mark.parametrize(
    "closes, reason",
    [([(10, 50)], "1 holds"), ([(10, 50), (60, 100)], "not increasing")],
)
def test_events_reject_episodes_off_the_rule(closes, reason):
    with pytest.raises(ValueError, match=reason):
        events(*episode(100, closes))


def test_tile_name():
    assert tile_name("Put the Two Characters tile in the rack.") == "Two Characters"
    with pytest.raises(ValueError):
        tile_name("Stand the tile up.")


def test_annotate_writes_subtasks_lerobot_renders(dataset):
    before = pq.read_table(dataset / "data/chunk-000/file-000.parquet")
    annotate(dataset, "user/repo", "abc123")
    after = pq.read_table(dataset / "data/chunk-000/file-000.parquet")

    for name in before.column_names:
        assert after.column(name).equals(before.column(name)), name
    frames = after.to_pylist()
    assert all(frame[LANGUAGE_EVENTS] == [] for frame in frames)
    for frame in frames:
        persistent = frame[LANGUAGE_PERSISTENT]
        assert [row["style"] for row in persistent] == ["subtask"] * 5
        row = active_at(frame["timestamp"], persistent=persistent, style="subtask")
        starts = [row["timestamp"] for row in persistent]
        assert starts == sorted(starts)
        which = int(np.searchsorted(starts, frame["timestamp"], side="right")) - 1
        name = "Two Dots" if frame["episode_index"] == 0 else "Red Dragon"
        assert row["content"] == SUBTASKS[which].format(name=name)

    ep1 = next(f for f in frames if f["episode_index"] == 1)[LANGUAGE_PERSISTENT]
    assert [round(r["timestamp"] * 30) for r in ep1] == [0, 15, 70, 85, 110]
    ep0 = next(f for f in frames if f["episode_index"] == 0)[LANGUAGE_PERSISTENT]
    assert [round(r["timestamp"] * 30) for r in ep0] == [0, 15, 50, 65, 90]

    info = json.loads((dataset / "meta/info.json").read_text())
    assert {LANGUAGE_PERSISTENT, LANGUAGE_EVENTS} <= set(info["features"])
    assert "tools" not in info
    sidecar = json.loads((dataset / "meta" / SIDECAR).read_text())
    assert sidecar["source"] == {"repo_id": "user/repo", "revision": "abc123"}
    assert sidecar["episodes"]["1"]["holds"] == 4
    assert sidecar["episodes"]["1"]["stand_release"] == 70


def test_annotate_twice_writes_the_same(dataset):
    annotate(dataset)
    first = pq.read_table(dataset / "data/chunk-000/file-000.parquet")
    files = {p: p.read_bytes() for p in (dataset / "meta").iterdir()}
    annotate(dataset)
    assert pq.read_table(dataset / "data/chunk-000/file-000.parquet").equals(first)
    assert {p: p.read_bytes() for p in (dataset / "meta").iterdir()} == files


def test_annotate_writes_nothing_when_an_episode_fits_no_rule(tmp_path):
    write_dataset(tmp_path, [*EPISODES, (80, [(10, 40)], 0)])
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    found = annotate(tmp_path)
    assert found[2] == "1 holds, need 2 or more"
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_the_online_tracker_splits_a_recording_as_the_annotation_does():
    """A four-hold episode: laid flat at the stand spot twice, left upright
    there by the third hold, carried to the rack by the fourth."""
    frames, closes = 120, [(10, 40), (45, 55), (60, 70), (80, 110)]
    gripper, height = episode(frames, closes)
    t = np.arange(frames)
    y = np.where(t < 25, 0.0, np.where(t < 95, 0.173, -0.187))
    tilt = np.where(t < 60, 0.0, np.where(t < 95, 70.0, 90.0))
    half = np.radians(tilt) / 2
    quat = np.stack([np.sin(half), 0 * half, 0 * half, np.cos(half)], axis=1)
    starts = events(gripper, height).starts()
    expected = np.searchsorted(starts, t, side="right") - 1
    tracker = SubtaskTracker(1)
    online = [
        tracker.update(
            gripper[i : i + 1],
            height[i : i + 1].astype(float),
            y[i : i + 1],
            up_tilt_deg(quat[i : i + 1]),
        )[0]
        for i in t
    ]
    assert starts == (0, 15, 70, 85, 110)
    assert online == expected.tolist()
