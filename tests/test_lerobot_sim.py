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

from typing import ClassVar

import gymnasium as gym
import numpy as np
import pytest

from data.lerobot_format import from_lerobot_units, to_lerobot_units
from mahjong_lab.lerobot_sim import (
    CONVENTIONS,
    LeRobotSimEnv,
    describe,
    served_differences,
)

JOINT_RANGE = np.array([[-2.0, 2.0]] * 5 + [[-0.2, 1.8]], np.float32)
DATASET_GRIPPER_RANGE = JOINT_RANGE[5].astype(np.float64)
"""The gripper's range as the datasets were converted with it, read from a
recording's JSON."""


class IsaacLikeTask:
    """A served task in radians whose environment i ends its episode on its
    (i + 2)-th step, the first terminated and the second truncated, and is
    reset within that step, as Isaac Lab resets one. Each environment's
    joints and camera show how many steps its episode has run."""

    num_envs = 2
    fps = 30
    metadata: ClassVar[dict] = {"render_fps": 30}
    joint_range = JOINT_RANGE
    single_observation_space = gym.spaces.Dict(
        {
            "agent_pos": gym.spaces.Box(-np.inf, np.inf, (6,), np.float32),
            "pixels": gym.spaces.Dict(
                {"cam": gym.spaces.Box(0, 255, (2, 3, 3), np.uint8)}
            ),
        }
    )

    def __init__(self):
        self.episode_steps = np.zeros(self.num_envs, int)
        self.actions: list[np.ndarray] = []

    def _observation(self) -> dict:
        q = np.repeat(0.1 * self.episode_steps[:, None], 6, axis=1)
        frames = np.zeros((self.num_envs, 2, 3, 3), np.uint8)
        frames += self.episode_steps[:, None, None, None].astype(np.uint8)
        return {"agent_pos": q.astype(np.float32), "pixels": {"cam": frames}}

    def reset(self, seed=None, options=None):
        self.episode_steps[:] = 0
        return self._observation(), {}

    def step(self, action):
        self.actions.append(action)
        self.episode_steps += 1
        ends = self.episode_steps >= np.arange(self.num_envs) + 2
        terminated = ends & (np.arange(self.num_envs) == 0)
        truncated = ends & ~terminated
        self.episode_steps[ends] = 0
        reward = np.ones(self.num_envs, np.float32)
        return (
            self._observation(),
            reward,
            terminated,
            truncated,
            {"is_success": terminated},
        )

    def call(self, name, *args, **kwargs):
        return ("called", name)

    def get_attr(self, name):
        return ("got", name)

    def close(self):
        pass


@pytest.fixture
def task() -> IsaacLikeTask:
    return IsaacLikeTask()


@pytest.fixture
def served(task) -> LeRobotSimEnv:
    return LeRobotSimEnv(task)


# Bit for bit: float32 bounds round the gripper otherwise, and a rollout's
# policy and contacts grow one ulp into another episode.
def test_observes_the_joints_as_the_datasets_hold_them(served):
    served.reset()
    observation, *_ = served.step(np.zeros((2, 6), np.float32))
    radians = np.full((2, 6), 0.1, np.float32)
    np.testing.assert_array_equal(
        observation["agent_pos"], to_lerobot_units(radians, DATASET_GRIPPER_RANGE)
    )


def test_acts_as_the_datasets_hold_actions(served, task):
    served.reset()
    action = np.array([[10.0, -20.0, 30.0, 0.0, 45.0, 12.3456]] * 2, np.float32)
    served.step(action)
    np.testing.assert_array_equal(
        task.actions[0], from_lerobot_units(action, DATASET_GRIPPER_RANGE)
    )


def test_action_space_spans_the_joints_in_lerobot_units(served):
    space = served.single_action_space
    np.testing.assert_allclose(space.low[:5], np.degrees(JOINT_RANGE[:5, 0]), rtol=1e-6)
    np.testing.assert_allclose(
        space.high[:5], np.degrees(JOINT_RANGE[:5, 1]), rtol=1e-6
    )
    assert (space.low[5], space.high[5]) == (0.0, 100.0)


def test_an_ended_episode_stays_frozen_until_the_reset(served):
    served.reset()
    action = np.zeros((2, 6), np.float32)
    last_seen, *_ = served.step(action)
    later = [served.step(action) for _ in range(3)]
    for observation, _, terminated, truncated, info in later:
        np.testing.assert_array_equal(
            observation["pixels"]["cam"][0], last_seen["pixels"]["cam"][0]
        )
        np.testing.assert_array_equal(
            observation["agent_pos"][0], last_seen["agent_pos"][0]
        )
        assert terminated[0] and not truncated[0] and info["is_success"][0]
    assert [reward[0] for _, reward, *_ in later] == [1.0, 0.0, 0.0]
    observation, _, terminated, truncated, info = later[-1]
    assert truncated[1] and not terminated[1] and not info["is_success"][1]
    # The second environment ended on the third step, frozen as after the second.
    assert observation["pixels"]["cam"][1].max() == 2


def test_a_reset_unfreezes_the_batch(served):
    served.reset()
    for _ in range(4):
        served.step(np.zeros((2, 6), np.float32))
    observation, _ = served.reset()
    _, _, terminated, truncated, info = served.step(np.zeros((2, 6), np.float32))
    assert observation["pixels"]["cam"].max() == 0
    assert not (terminated | truncated | info["is_success"]).any()


def test_passes_calls_and_attributes_through(served):
    assert served.call("render") == ("called", "render")
    assert served.get_attr("task") == ("got", "task")


def test_describes_its_conventions_at_its_control_rate(served):
    assert served.description == {"fps": 30, **CONVENTIONS}
    assert served.description["semantics"] == "so101-joint-degrees-v1"
    assert served.description["state_names"][5] == "gripper.pos"


def test_served_differences_name_each_key_that_differs():
    assert served_differences(describe(30), fps=30) == []
    other = {**describe(15), "control": "delta"}
    differences = served_differences(other, fps=30)
    assert len(differences) == 2
    assert differences[0].startswith("fps: the server has 15")
    assert differences[1].startswith("control: the server has 'delta'")
    assert served_differences(None, fps=30) == [
        "the server describes no conventions: it predates them"
    ]
