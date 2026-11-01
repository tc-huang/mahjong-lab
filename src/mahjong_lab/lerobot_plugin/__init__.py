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

"""The mahjong tasks as a LeRobot plugin: `--env.discover_packages_path=
mahjong_lab.lerobot_plugin` makes LeRobot import this package and each module in it,
and mahjong_env registers `--env.type=mahjong` as it is imported. LeRobot
walks the package's modules, so the plugin has to be a package; see
mahjong_env for what it does.
"""
