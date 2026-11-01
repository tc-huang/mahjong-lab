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

"""The reach task for the SO-101, driven by common.env_cfg's absolute joint
position targets, one config class per number of tiles: Reach1SO101EnvCfg
to Reach17SO101EnvCfg, and one per set in FACE_SETS, e.g.
Reach7TwosFacesSO101EnvCfg."""

from isaaclab.utils import configclass

from mahjong_lab.tasks.reach.config.so101 import TASKS, cfg_name
from mahjong_lab.tasks.reach.reach_env_cfg import ReachEnvCfg


def with_tiles(name: str, n: int, face_set: str | None) -> type[ReachEnvCfg]:
    """ReachEnvCfg with n tiles and face_set, named name and kept in this
    module, where the task's registration looks it up."""

    # Named apart from the fields: a class body reads a name it assigns
    # from the module, not from this function.
    @configclass
    class Variant(ReachEnvCfg):
        num_tiles: int = n
        faces: str | None = face_set

    Variant.__name__ = Variant.__qualname__ = name
    Variant.__module__ = __name__
    return Variant


globals().update({cfg_name(n, s): with_tiles(cfg_name(n, s), n, s) for n, s in TASKS})
