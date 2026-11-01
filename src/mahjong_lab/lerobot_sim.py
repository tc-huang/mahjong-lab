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

"""The mahjong tasks as LeRobot's simulator server describes and serves a
simulator (huggingface/lerobot#4888), so that moving onto it later changes the
transport, not what a policy sees.

CONVENTIONS is what every served task declares, under the keys an EnvHub
env.py's LEROBOT_SIM uses: the SO-101 follower's joints in its dataset units,
the arm in degrees and the gripper on 0 to 100 (data.lerobot_format),
commanded as absolute positions. LeRobotSimEnv serves a task in those units,
and keeps each ended episode's last observation, flags and success until the
batch resets. served_differences() is the client's check of a server's
description against them.

Imports only numpy, gymnasium and modules free of Isaac Lab: the LeRobot
plugin, in the uv environment, imports this as well as serve.py does.
"""

import numpy as np
from gymnasium import spaces

from data.lerobot_format import (
    GRIPPER,
    ROBOT_TYPE,
    from_lerobot_units,
    joint_feature_names,
    to_lerobot_units,
)
from mahjong_lab.assets import SO101_JOINTS

DESCRIPTION_KEY = "lerobot_sim"
"""Where a server's describe reply holds its description."""
JOINT_FEATURES = joint_feature_names(SO101_JOINTS)
CONVENTIONS = {
    "control": "position",
    "semantics": "so101-joint-degrees-v1",
    "state_names": JOINT_FEATURES,
    "action_names": JOINT_FEATURES,
    "gripper_indices": [GRIPPER],
    "robot_type": ROBOT_TYPE,
}
"""What every served task declares besides its control rate. The semantics
are those LeRobot's own SO-101 Isaac Sim environment declares,
lerobot/so101-tabletop-isaac."""


def describe(fps: int) -> dict:
    """A served task's description at control rate fps, as JSON."""
    return {"fps": fps, **CONVENTIONS}


def served_differences(served: dict | None, fps: int) -> list[str]:
    """What a server's description says otherwise than a client at fps
    expects, one line per key; empty when they agree. served is None from a
    server older than the description, which took actions in radians."""
    if served is None:
        return ["the server describes no conventions: it predates them"]
    return [
        f"{key}: the server has {served.get(key)!r}, the client expects {value!r}"
        for key, value in describe(fps).items()
        if served.get(key) != value
    ]


class LeRobotSimEnv:
    """A task's vector env served in CONVENTIONS, each ended episode frozen.

    env is one of serve.py's vector envs: joint positions and its joint_range,
    (6, 2), in radians, over an Isaac Lab env that resets an environment
    within the step that ends its episode. An ended environment therefore
    keeps the observation from before that step, the last of its episode,
    with its flags and success latched and no reward, until the next reset,
    as LeRobot's simulator server keeps a world's terminal transition.

    render, which lerobot-eval's videos take, passes through unfrozen: a
    video ends with its episode.
    """

    def __init__(self, env):
        self.env = env
        self.num_envs = env.num_envs
        self.metadata = env.metadata
        self.single_observation_space = env.single_observation_space
        # In float64, as the datasets were converted from a recording's JSON:
        # float32 bounds round the gripper one ulp otherwise.
        self.gripper_range = env.joint_range[GRIPPER].astype(np.float64)
        low, high = env.joint_range.T
        self.single_action_space = spaces.Box(
            to_lerobot_units(low, self.gripper_range),
            to_lerobot_units(high, self.gripper_range),
            dtype=np.float32,
        )
        self.description = describe(env.fps)
        self._observation: dict = {}
        self._terminated = np.zeros(self.num_envs, bool)
        self._truncated = np.zeros(self.num_envs, bool)
        self._success = np.zeros(self.num_envs, bool)

    def reset(self, seed=None, options=None):
        observation, info = self.env.reset(seed=seed, options=options)
        self._observation = self._in_lerobot_units(observation)
        for latched in (self._terminated, self._truncated, self._success):
            latched[:] = False
        return self._observation, info

    def step(self, action):
        sim_action = from_lerobot_units(np.asarray(action), self.gripper_range)
        observation, reward, terminated, truncated, info = self.env.step(sim_action)
        running = ~(self._terminated | self._truncated)
        self._terminated[running] = terminated[running]
        self._truncated[running] = truncated[running]
        self._success[running] = info["is_success"][running]
        still_running = running & ~(terminated | truncated)
        observation = self._in_lerobot_units(observation)
        if not still_running.all():
            observation = _select(still_running, observation, self._observation)
        self._observation = observation
        return (
            observation,
            np.where(running, reward, 0.0).astype(np.float32),
            self._terminated.copy(),
            self._truncated.copy(),
            {**info, "is_success": self._success.copy()},
        )

    def _in_lerobot_units(self, observation: dict) -> dict:
        agent_pos = to_lerobot_units(observation["agent_pos"], self.gripper_range)
        return {**observation, "agent_pos": agent_pos}

    def call(self, name, *args, **kwargs):
        return self.env.call(name, *args, **kwargs)

    def get_attr(self, name):
        return self.env.get_attr(name)

    def close(self):
        self.env.close()


def _select(mask: np.ndarray, chosen: dict, otherwise: dict) -> dict:
    """chosen's arrays for the environments mask holds, otherwise's for the
    rest, through nested dicts of (envs, ...) arrays."""
    selected: dict[str, dict | np.ndarray] = {}
    for key, value in chosen.items():
        if isinstance(value, dict):
            selected[key] = _select(mask, value, otherwise[key])
        else:
            per_env = mask.reshape(-1, *[1] * (value.ndim - 1))
            selected[key] = np.where(per_env, value, otherwise[key])
    return selected
