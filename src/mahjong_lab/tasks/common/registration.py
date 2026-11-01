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

"""Each task's gymnasium ID and config class name, from its (tiles, face set),
and registering them."""

import gymnasium as gym


def _name(task: str, num_tiles: int, faces: str | None) -> str:
    named = "" if faces is None else f"{faces.capitalize()}Faces"
    return f"{task}{num_tiles}{named}"


def task_id(task: str, num_tiles: int, faces: str | None = None) -> str:
    """E.g. Mahjong-Reach7TwosFaces-SO101-v1 for ("Reach", 7, "twos")."""
    return f"Mahjong-{_name(task, num_tiles, faces)}-SO101-v1"


def cfg_name(task: str, num_tiles: int, faces: str | None = None) -> str:
    """The task's config class in its joint_pos_env_cfg, e.g.
    Reach7TwosFacesSO101EnvCfg."""
    return f"{_name(task, num_tiles, faces)}SO101EnvCfg"


def register(
    task: str, tasks: tuple[tuple[int, str | None], ...], package: str
) -> None:
    """Registers each (tiles, face set) in tasks, its config class looked up
    in package's joint_pos_env_cfg."""
    for num_tiles, faces in tasks:
        gym.register(
            id=task_id(task, num_tiles, faces),
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{package}.joint_pos_env_cfg:"
                f"{cfg_name(task, num_tiles, faces)}",
            },
        )
