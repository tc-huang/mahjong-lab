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
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

# A PEP 723 script, not a package module: load it from its path.
_SPEC = importlib.util.spec_from_file_location(
    "hold_pose", Path(__file__).parents[1] / "scripts/real/hold_pose.py"
)
assert _SPEC is not None and _SPEC.loader is not None
hold_pose = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hold_pose)

NAMES = [f"{joint}.pos" for joint in ("shoulder_lift", "elbow_flex", "gripper")]
TARGET = np.array([10.0, -20.0, 9.0])
SAG = np.array([1.9, -1.6, 0.0])


class _SaggingRobot:
    """A follower whose P-only servos stop SAG short of each goal."""

    def __init__(self, state):
        self.state = np.asarray(state, dtype=float)

    def get_observation(self):
        return dict(zip(NAMES, self.state, strict=True))

    def send_action(self, action):
        self.state = np.array([action[name] for name in NAMES]) - SAG
        return action


@pytest.fixture
def arm(monkeypatch):
    monkeypatch.setattr(hold_pose.time, "sleep", lambda _: None)
    return hold_pose.Arm(_SaggingRobot(np.zeros(3)), NAMES)


def test_settle_closes_the_sag(arm):
    arm.move(TARGET, speed=1000.0)
    assert not np.allclose(arm.read(), TARGET, atol=0.3)

    goal, measured, settled = arm.settle(
        TARGET, gain=0.1, max_offset=5.0, tolerance=0.3, timeout=5.0
    )

    assert settled
    np.testing.assert_allclose(measured, TARGET, atol=0.3)
    np.testing.assert_allclose(goal - TARGET, SAG, atol=0.3)


def test_settle_step_keeps_within_max_offset():
    goal = hold_pose.settle_step(
        TARGET, TARGET - 100.0, TARGET, gain=1.0, max_offset=5.0
    )
    np.testing.assert_allclose(goal, TARGET + 5.0)


def test_settle_reports_a_timeout(arm):
    *_, settled = arm.settle(
        TARGET, gain=0.1, max_offset=5.0, tolerance=0.3, timeout=0.0
    )
    assert not settled


def _dataset(root):
    (root / "meta").mkdir(parents=True)
    info = {"features": {"observation.state": {"names": NAMES}}}
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "data/chunk-000").mkdir(parents=True)
    table = pa.table(
        {
            "episode_index": [0, 0, 1, 1],
            "frame_index": [0, 1, 0, 1],
            "observation.state": [[0.0] * 3, [1.0] * 3, TARGET.tolist(), [2.0] * 3],
        }
    )
    pq.write_table(table, root / "data/chunk-000/file-000.parquet")


def test_reference_state_reads_the_frame(tmp_path):
    _dataset(tmp_path)
    state, names = hold_pose.reference_state(tmp_path, episode=1, frame=0)
    np.testing.assert_allclose(state, TARGET)
    assert names == NAMES


def test_reference_state_rejects_a_missing_frame(tmp_path):
    _dataset(tmp_path)
    with pytest.raises(SystemExit):
        hold_pose.reference_state(tmp_path, episode=1, frame=5)
