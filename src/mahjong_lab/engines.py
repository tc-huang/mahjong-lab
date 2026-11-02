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

"""The physics engines and renderers the tasks run on, by name. No Isaac
Lab import, for what reads the command lines without it: record_args, the
launchers' Hub repos (hub_repos)."""

RENDERER = {
    "newton_mjwarp": "newton_renderer",
    "isaacsim_physx": "isaacsim_rtx",
    "ovphysx": "ovrtx",
}
"""The cameras' renderer per engine. Under PhysX, Newton's renderer left
gripper_cam where it started: the links' poses only reach a camera prim
riding them through Kit's own cameras. OvPhysX cannot share a process with
Kit, so its cameras take OVRTX, the RTX renderer without Kit."""
PHYSICS = tuple(RENDERER)
SKIP_FRAMES = {"newton_mjwarp": 0, "isaacsim_physx": 10, "ovphysx": 10}
"""Frames record.py drops at each episode's start by default, and the steps
its policy holds the arm still then: RTX keeps the last episode's tiles for
about 10 frames after a reset (docs/recording.md, measured under Isaac Sim's
RTX, not OVRTX); Newton's renderer keeps no history."""
KITLESS = tuple(p for p in PHYSICS if p != "isaacsim_physx")
"""The engines that run without Kit. A renderer that reads Newton's model,
as Newton's and mirabilis do, follows a camera riding a link on them, and
not under Kit, as RENDERER says."""
MIRABILIS_QUALITIES = ("newton", "high", "mac")
"""mirabilis' color tiers: newton draws the frames Newton's renderer does;
high and mac add soft shadows, the dome light and the USD materials."""
