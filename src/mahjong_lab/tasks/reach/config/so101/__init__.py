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

"""Registers Mahjong-Reach1-SO101-v1 to Mahjong-Reach17-SO101-v1, and per
set in FACE_SETS a task laying one tile of each of its faces, e.g.
Mahjong-Reach7TwosFaces-SO101-v1."""

from mahjong_lab.tasks.common import registration
from mahjong_lab.tasks.common.spec import FACE_SETS, MAX_TILES

TASKS: tuple[tuple[int, str | None], ...] = (
    *((n, None) for n in range(1, MAX_TILES + 1)),
    *((len(s), name) for name, s in FACE_SETS.items()),
)
"""(tiles, face set) of each registered task, the face set None for all 42
faces."""


def task_id(num_tiles: int, faces: str | None = None) -> str:
    """E.g. Mahjong-Reach7TwosFaces-SO101-v1."""
    return registration.task_id("Reach", num_tiles, faces)


def cfg_name(num_tiles: int, faces: str | None = None) -> str:
    """The task's config class in joint_pos_env_cfg, e.g.
    Reach7TwosFacesSO101EnvCfg."""
    return registration.cfg_name("Reach", num_tiles, faces)


registration.register("Reach", TASKS, __name__)
