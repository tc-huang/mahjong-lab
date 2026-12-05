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

"""lerobot-eval with each environment's subtask predicted by the policy.

A FineART-VLA checkpoint acts on a subtask prompt ("pick up the standing
tile"), never on the whole task it trained to predict subtasks from, and
lerobot-eval has no way to ask it for one. This runs lerobot-eval with its
rollout's preprocessor wrapped: whenever the policy is about to predict a new
action chunk, every n_action_steps steps, each environment's observation goes
through a copy of the preprocessor as a next_subtask query on the task the
server gives, policy.generate_text answers it, and the answers are the
prompts the chunk is predicted from. The copy keeps the query off the
preprocessor's own state, as LeRobot's PolicyRunner keeps its language
processors apart.

Each answer goes to SUBTASK_LOG, one JSON line per environment and chunk:
the rollout (batch), its step, the environment, the task and the subtask, to
compare with the subtask serve.py's tracker logs for the episode.

    serve.py --task stand_rack --subtasks predict --lerobot-eval <checkpoint> ...

starts it in place of lerobot-eval; arguments are lerobot-eval's.
"""

import copy
import json
import os
from pathlib import Path

import torch
from lerobot.scripts import lerobot_eval
from lerobot.utils.constants import QUERY_KIND, QUERY_TEXT

# Registers the preprocessor step a checkpoint may name.
from models import split_camera  # noqa: F401


def one_env(observation: dict, index: int) -> dict:
    """Environment index's slice of a batched observation, without its task."""
    out = {}
    for key, value in observation.items():
        if key == "task":
            continue
        if torch.is_tensor(value) and value.ndim > 0:
            out[key] = value[index : index + 1]
        elif isinstance(value, list | tuple):
            out[key] = [value[index]]
        else:
            out[key] = value
    return out


class SubtaskPrompts:
    """A rollout's preprocessor, the tasks it is given replaced by the
    subtasks the policy predicts from them at each new chunk."""

    def __init__(self, policy, preprocessor, rollout: int, log: Path | None):
        self.policy = policy
        self.preprocessor = preprocessor
        self.language = copy.deepcopy(preprocessor)
        self.rollout = rollout
        self.log = log
        self.step = 0
        self.subtasks: list[str] | None = None

    def __call__(self, observation: dict) -> dict:
        tasks = list(observation["task"])
        if self.subtasks is None or len(self.policy._action_queue) == 0:
            self.subtasks = [
                self.predict(observation, i, t) for i, t in enumerate(tasks)
            ]
            self._write(tasks)
        self.step += 1
        return self.preprocessor({**observation, "task": list(self.subtasks)})

    def predict(self, observation: dict, index: int, task: str) -> str:
        query = one_env(observation, index)
        query[QUERY_KIND] = "next_subtask"
        query[QUERY_TEXT] = task
        with torch.inference_mode():
            return self.policy.generate_text(self.language(query)).strip()

    def _write(self, tasks: list[str]) -> None:
        if self.log is None:
            return
        with self.log.open("a") as f:
            for env, (task, subtask) in enumerate(
                zip(tasks, self.subtasks, strict=True)
            ):
                row = {
                    "rollout": self.rollout,
                    "step": self.step,
                    "env": env,
                    "task": task,
                    "subtask": subtask,
                }
                f.write(json.dumps(row) + "\n")

    def __getattr__(self, name):
        return getattr(self.preprocessor, name)


def predicting(rollout, log: Path | None):
    """rollout, its preprocessor wrapped in SubtaskPrompts."""
    count = 0

    def wrapped(
        env, policy, env_preprocessor, env_postprocessor, preprocessor, *a, **k
    ):
        nonlocal count
        prompts = SubtaskPrompts(policy, preprocessor, count, log)
        count += 1
        return rollout(
            env, policy, env_preprocessor, env_postprocessor, prompts, *a, **k
        )

    return wrapped


def main() -> None:
    log = os.environ.get("SUBTASK_LOG")
    lerobot_eval.rollout = predicting(lerobot_eval.rollout, Path(log) if log else None)
    lerobot_eval.main()


if __name__ == "__main__":
    main()
