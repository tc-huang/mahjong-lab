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

"""The mahjong tasks, imported by Isaac Lab through the isaaclab.tasks entry
point; importing them registers every task with gymnasium."""

from mahjong_lab.tasks.rack.config import so101 as rack_so101  # noqa: F401
from mahjong_lab.tasks.reach.config import so101 as reach_so101  # noqa: F401
from mahjong_lab.tasks.stand.config import so101 as stand_so101  # noqa: F401
from mahjong_lab.tasks.tray.config import so101 as tray_so101  # noqa: F401
