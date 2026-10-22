"""The Isaac Lab mahjong tasks as a LeRobot environment, `--env.type=mahjong`.

The task runs in env.lightbox.isaaclab.serve, in Isaac Lab's Python; this
package runs in the repository's uv environment, with LeRobot, as the two
cannot share one (see the README). It connects to the server as a
RemoteVectorEnv. Load it into lerobot-eval with --env.discover_packages_path,
which takes a package, e.g. with the server listening on 8765 with
--num_envs 2:

    PYTHONPATH=src uv run lerobot-eval --policy.path=<checkpoint> \
        --env.discover_packages_path=env.lightbox.lerobot_plugin --env.type=mahjong \
        --eval.batch_size=2 --eval.n_episodes=10

The server observes and acts in radians. The processors here convert to and
from the units of the SO-101 datasets, degrees and the gripper on 0 to 100,
with the functions src/data/sim_to_lerobot.py converts recordings with.
"""

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.envs.configs import EnvConfig
from lerobot.processor import PolicyProcessorPipeline
from lerobot.processor.pipeline import (
    ObservationProcessorStep,
    PolicyActionProcessorStep,
)
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

from data.sim_to_lerobot import from_lerobot_units, to_lerobot_units
from env.lightbox import split_camera  # noqa: F401  (registers its step)
from env.remote.client import RemoteVectorEnv

JOINTS = 6


@dataclass
class StateToLeRobotUnits(ObservationProcessorStep):
    gripper_range: tuple[float, float] = (0.0, 1.0)

    def observation(self, observation):
        state = observation[OBS_STATE]
        converted = to_lerobot_units(
            state.cpu().numpy(), np.asarray(self.gripper_range)
        )
        observation[OBS_STATE] = torch.from_numpy(converted).to(state.device)
        return observation

    def transform_features(self, features):
        return features


@dataclass
class ActionFromLeRobotUnits(PolicyActionProcessorStep):
    gripper_range: tuple[float, float] = (0.0, 1.0)

    def action(self, action):
        converted = from_lerobot_units(
            action.cpu().numpy(), np.asarray(self.gripper_range)
        )
        return torch.from_numpy(converted).to(action.device)

    def transform_features(self, features):
        return features


@EnvConfig.register_subclass("mahjong")
@dataclass
class MahjongEnv(EnvConfig):
    """task: the Isaac Lab task id the server must run; None takes any.
    gripper_range: the gripper's joint range in radians, from the server."""

    task: str | None = None
    fps: int = 30
    url: str = "ws://127.0.0.1:8765"
    connect_timeout_s: float = 600.0
    timeout_s: float = 300.0
    # Print where the time per step went every that many steps; 0 never does.
    report_every: int = 0
    cameras: list[str] = field(default_factory=lambda: ["side_cam", "gripper_cam"])
    image_height: int = 480
    image_width: int = 640
    gripper_range: list[float] | None = None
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
        self.gripper_range = [
            float(v) for v in env.description["joint_range"][JOINTS - 1]
        ]
        return {self.type: {0: env}}

    def _check(self, env: RemoteVectorEnv, n_envs: int) -> None:
        """Fail before the rollout if the server runs something else."""
        served = env.description["task"]
        if self.task is not None and served != self.task:
            raise ValueError(f"the server runs {served}, not {self.task}")
        if env.num_envs != n_envs:
            raise ValueError(
                f"the server runs {env.num_envs} environments: pass "
                f"--eval.batch_size={env.num_envs}, or restart it with --num_envs {n_envs}"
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

    def get_env_processors(self):
        if self.gripper_range is None:
            raise ValueError(
                "create the environment first: the server has the gripper range"
            )
        gripper_range = (self.gripper_range[0], self.gripper_range[1])
        return (
            PolicyProcessorPipeline(steps=[StateToLeRobotUnits(gripper_range)]),
            PolicyProcessorPipeline(steps=[ActionFromLeRobotUnits(gripper_range)]),
        )
