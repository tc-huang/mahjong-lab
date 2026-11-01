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

"""Registers the rack tasks: Mahjong-StandRack7TwosFaces-SO101-v1 and
Mahjong-Rack7TwosFaces-SO101-v1, the twos set's seven faces, one tile of
each, as the stand task's Mahjong-Stand7TwosFaces-SO101-v1; and
Mahjong-StandRack1RedFaces-SO101-v1 and Mahjong-Rack1RedFaces-SO101-v1, the
Red Dragon alone, as the stand task's Mahjong-Stand1RedFaces-SO101-v1."""

from mahjong_lab.tasks.common import registration

STARTS = {"StandRack": False, "Rack": True}
"""Each kind of task, and whether its episodes start with the target
standing at the stand spot."""
TASKS: tuple[tuple[str, int, str | None], ...] = tuple(
    (kind, n, faces) for kind in STARTS for n, faces in ((7, "twos"), (1, "red"))
)
"""(kind, tiles, face set) of each registered task; joint_pos_env_cfg has a
config class for each."""


def task_id(kind: str, num_tiles: int, faces: str | None = None) -> str:
    return registration.task_id(kind, num_tiles, faces)


for _kind in STARTS:
    registration.register(
        _kind, tuple((n, s) for k, n, s in TASKS if k == _kind), __name__
    )
