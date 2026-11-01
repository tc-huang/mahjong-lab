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

"""The datasets' tools: converting Isaac Lab recordings into LeRobot's
format (lerobot_format, isaaclab_to_lerobot), fixing their stats
(global_quantiles), inspecting hover dwell (hover_dwell), checking
a recording before it leaves its instance (check_dataset), and pushing them
to the Hub (push_to_hub)."""
