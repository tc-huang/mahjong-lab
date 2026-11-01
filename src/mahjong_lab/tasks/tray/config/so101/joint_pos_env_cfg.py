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

"""The tray task for the SO-101, driven by common.env_cfg's absolute joint
position targets: a config class per registered task."""

from isaaclab.utils import configclass

from mahjong_lab.tasks.tray.tray_env_cfg import TrayEnvCfg


@configclass
class Tray7TwosFacesSO101EnvCfg(TrayEnvCfg):
    num_tiles: int = 7
    faces: str | None = "twos"


@configclass
class Tray1RedFacesSO101EnvCfg(TrayEnvCfg):
    num_tiles: int = 1
    faces: str | None = "red"
