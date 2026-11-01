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

"""The Isaac Lab mahjong tasks as a LeRobot environment, `--env.type=mahjong`.

The task runs in mahjong_lab.scripts.serve, in Isaac Lab's Python; this
package runs in the repository's uv environment, with LeRobot, as the two
cannot share one (see the README). It connects to the server as a
RemoteVectorEnv. Load it into lerobot-eval with --env.discover_packages_path,
which takes a package, e.g. with the server listening on 8765 with
--num-envs 2:

    PYTHONPATH=src uv run lerobot-eval --policy.path=<checkpoint> \\
        --env.discover_packages_path=mahjong_lab.lerobot_plugin --env.type=mahjong \\
        --eval.batch_size=2 --eval.n_episodes=10

The server observes and acts in the SO-101 datasets' units, as LeRobot's
simulator server does (mahjong_lab.lerobot_sim), so the policy's own
processors are all a rollout needs. Before it, the environment checks that
the server describes those conventions, at this config's fps.
"""

from dataclasses import dataclass, field

import gymnasium as gym
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.envs.configs import EnvConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

from mahjong_lab.lerobot_sim import DESCRIPTION_KEY, served_differences
from mahjong_lab.remote.client import RemoteVectorEnv
from models import split_camera  # noqa: F401  (registers its step)

JOINTS = 6


@EnvConfig.register_subclass("mahjong")
@dataclass
class MahjongEnv(EnvConfig):
    """task: the Isaac Lab task id the server must run; None takes any."""

    task: str | None = None
    fps: int = 30
    url: str = "ws://127.0.0.1:8765"
    connect_timeout_s: float = 600.0
    timeout_s: float = 300.0
    # Print where the time per step went every that many steps; 0 never does.
    report_every: int = 0
    cameras: list[str] = field(default_factory=lambda: ["front_cam", "gripper_cam"])
    image_height: int = 480
    image_width: int = 640
    features: dict[str, PolicyFeature] = field(default_factory=dict)
    features_map: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        self.features[ACTION] = PolicyFeature(type=FeatureType.ACTION, shape=(JOINTS,))
        self.features["agent_pos"] = PolicyFeature(
            type=FeatureType.STATE, shape=(JOINTS,)
        )
        self.features_map[ACTION] = ACTION
        self.features_map["agent_pos"] = OBS_STATE
        for camera in self.cameras:
            # Keyed by the policy's name, not pixels/<camera>: lerobot-eval's
            # --eval.recording names the dataset's columns by these keys, which
            # may not hold a '/', and matches them to observation.images.*.
            key = f"{OBS_IMAGES}.{camera}"
            self.features[key] = PolicyFeature(
                type=FeatureType.VISUAL, shape=(self.image_height, self.image_width, 3)
            )
            self.features_map[key] = key

    @property
    def gym_kwargs(self) -> dict:
        return {}

    def create_envs(self, n_envs: int, use_async_envs: bool = False):
        env = RemoteVectorEnv(
            self.url,
            connect_timeout=self.connect_timeout_s,
            timeout=self.timeout_s,
            report_every=self.report_every,
        )
        try:
            self._check(env, n_envs)
        except ValueError:
            env.close()
            raise
        return {self.type: {0: env}}

    def _check(self, env: RemoteVectorEnv, n_envs: int) -> None:
        """Fail before the rollout if the server runs something else."""
        served = env.description["task"]
        if self.task is not None and served != self.task:
            raise ValueError(f"the server runs {served}, not {self.task}")
        differences = served_differences(env.description.get(DESCRIPTION_KEY), self.fps)
        if differences:
            raise ValueError(
                "the server's conventions differ: " + "; ".join(differences)
            )
        if env.num_envs != n_envs:
            raise ValueError(
                f"the server runs {env.num_envs} environments: pass "
                f"--eval.batch_size={env.num_envs}, or restart it with --num-envs {n_envs}"
            )
        observation_space = env.single_observation_space
        assert isinstance(observation_space, gym.spaces.Dict)
        pixels = observation_space["pixels"]
        assert isinstance(pixels, gym.spaces.Dict)
        for camera in self.cameras:
            shape = (self.image_height, self.image_width, 3)
            if camera not in pixels.spaces or pixels[camera].shape != shape:
                raise ValueError(
                    f"the server has no {camera} of shape {shape}: {pixels}"
                )
