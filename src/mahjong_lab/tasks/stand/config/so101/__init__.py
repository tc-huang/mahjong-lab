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

"""Registers Mahjong-Stand7TwosFaces-SO101-v1: the twos set's seven faces,
one tile of each, as the tray task's Mahjong-Tray7TwosFaces-SO101-v1; and
Mahjong-Stand1RedFaces-SO101-v1, the Red Dragon alone, as
Mahjong-Tray1RedFaces-SO101-v1."""

from mahjong_lab.tasks.common import registration

TASKS: tuple[tuple[int, str | None], ...] = ((7, "twos"), (1, "red"))
"""(tiles, face set) of each registered task; joint_pos_env_cfg has a
config class for each."""


def task_id(num_tiles: int, faces: str | None = None) -> str:
    return registration.task_id("Stand", num_tiles, faces)


TASK_IDS: dict[tuple[int, str | None], str] = {t: task_id(*t) for t in TASKS}
"""Each registered task's ID, by (tiles, face set)."""

registration.register("Stand", TASKS, __name__)
