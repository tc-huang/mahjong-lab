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

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from lerobot.envs.utils import env_to_policy_features

from mahjong_lab.lerobot_plugin.mahjong_env import MahjongEnv
from mahjong_lab.lerobot_sim import describe

CAMERA = gym.spaces.Box(0, 255, (480, 640, 3), np.uint8)


def served_env(lerobot_sim: dict | None, num_envs: int = 2) -> SimpleNamespace:
    """What MahjongEnv reads of a RemoteVectorEnv: its description and spaces."""
    description = {"task": "Mahjong-Tray1RedFaces-SO101-v1"}
    if lerobot_sim is not None:
        description["lerobot_sim"] = lerobot_sim
    pixels = gym.spaces.Dict({"front_cam": CAMERA, "gripper_cam": CAMERA})
    return SimpleNamespace(
        description=description,
        num_envs=num_envs,
        single_observation_space=gym.spaces.Dict({"pixels": pixels}),
    )


def test_mahjong_env_config_features():
    features = env_to_policy_features(MahjongEnv())
    assert features["observation.images.front_cam"].shape == (3, 480, 640)
    assert features["observation.images.gripper_cam"].shape == (3, 480, 640)
    assert features["observation.state"].shape == (6,)
    assert features["action"].shape == (6,)


def test_takes_a_server_in_its_conventions():
    MahjongEnv()._check(served_env(describe(fps=30)), n_envs=2)


def test_refuses_a_server_older_than_the_conventions():
    with pytest.raises(ValueError, match="describes no conventions"):
        MahjongEnv()._check(served_env(None), n_envs=2)


def test_refuses_another_control_rate():
    with pytest.raises(ValueError, match="fps: the server has 15"):
        MahjongEnv()._check(served_env(describe(fps=15)), n_envs=2)


def test_refuses_another_batch_size():
    with pytest.raises(ValueError, match="--eval.batch_size=4"):
        MahjongEnv()._check(served_env(describe(fps=30), num_envs=4), n_envs=2)
