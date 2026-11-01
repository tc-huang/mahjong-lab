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

"""What LeRobot's own VLA policies are given; no policy of our own.

split_camera shows pi0.5 a camera as overlapping crops; openpi_processors
formats its prompt and augments images as openpi does; policy_view writes
frames as pi0, pi0.5 or SmolVLA receive them, to check a camera layout by
eye. A saved pipeline loads openpi_processors' steps by class path,
models.openpi_processors.*, so published checkpoints need this module where
it is: do not rename or move it.
"""
