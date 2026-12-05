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
import sys
from pathlib import Path

import pytest
import torch
from lerobot.utils.constants import QUERY_KIND, QUERY_TEXT


@pytest.fixture(scope="module")
def subtasks():
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "eval"))
    import lerobot_eval_subtasks

    return lerobot_eval_subtasks


class Preprocessor:
    """Records what it is called with; its calls count as its state."""

    def __init__(self):
        self.calls = []

    def __call__(self, observation):
        self.calls.append(observation)
        return observation

    def reset(self):
        self.calls.append("reset")


class Policy:
    """Answers a query with the environment's state; a chunk lasts two steps."""

    def __init__(self):
        self._action_queue = []
        self.queries = []

    def generate_text(self, batch):
        self.queries.append(batch)
        return f" subtask {int(batch['observation.state'][0, 0])} "

    def select_action(self, batch):
        if not self._action_queue:
            self._action_queue = [0, 0]
        return self._action_queue.pop()


def observation(step: int) -> dict:
    return {
        "observation.state": torch.tensor([[0.0 + step], [10.0 + step]]),
        "task": ["Put the Two Dots tile in the rack.", "Put the East Wind tile."],
    }


def test_one_env_slices_tensors_and_lists_and_drops_the_task(subtasks):
    sliced = subtasks.one_env(
        {"x": torch.arange(6).reshape(3, 2), "names": ["a", "b", "c"], "n": 3,
         "task": ["t0", "t1", "t2"]},
        1,
    )  # fmt: skip
    assert sliced["x"].tolist() == [[2, 3]]
    assert sliced["names"] == ["b"] and sliced["n"] == 3 and "task" not in sliced


def test_each_chunk_is_prompted_with_the_subtasks_predicted_for_it(subtasks, tmp_path):
    policy, pre, log = Policy(), Preprocessor(), tmp_path / "subtasks.jsonl"
    prompts = subtasks.SubtaskPrompts(policy, pre, rollout=4, log=log)
    seen = []
    for step in range(4):
        batch = prompts(observation(step))
        seen.append(batch["task"])
        policy.select_action(batch)
    # Predicted at steps 0 and 2, when the policy starts a chunk.
    assert seen == [["subtask 0", "subtask 10"]] * 2 + [["subtask 2", "subtask 12"]] * 2
    assert len(policy.queries) == 4
    query = policy.queries[0]
    assert query[QUERY_KIND] == "next_subtask"
    assert query[QUERY_TEXT] == "Put the Two Dots tile in the rack."
    assert query["observation.state"].tolist() == [[0.0]]
    # The queries went through a copy: the preprocessor saw the four prompts only.
    assert len(pre.calls) == 4 and all(QUERY_KIND not in c for c in pre.calls)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(r["rollout"], r["step"], r["env"]) for r in rows] == [
        (4, 0, 0), (4, 0, 1), (4, 2, 0), (4, 2, 1),
    ]  # fmt: skip
    assert rows[1]["subtask"] == "subtask 10"
    prompts.reset()
    assert pre.calls[-1] == "reset"


def test_the_rollout_gets_the_prompts_in_place_of_its_preprocessor(subtasks):
    got = []

    def rollout(env, policy, env_preprocessor, env_postprocessor, preprocessor, **k):
        got.append((preprocessor, k))
        return "data"

    wrapped = subtasks.predicting(rollout, None)
    pre = Preprocessor()
    for _ in range(2):
        assert (
            wrapped(
                env="e", policy=Policy(), env_preprocessor=None,
                env_postprocessor=None, preprocessor=pre, postprocessor="post",
            )
            == "data"
        )  # fmt: skip
    assert [p.rollout for p, _ in got] == [0, 1]
    assert got[0][0].preprocessor is pre and got[0][1] == {"postprocessor": "post"}
