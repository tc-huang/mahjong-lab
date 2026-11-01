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

"""How far a tray task's scene moves per episode: the arm's base
(TrayEnvCfg.arm_pose_range), front_cam (TrayEnvCfg.front_cam_jitter) and
the tray (TrayEnvCfg.tray_pose_range). TrayEnvCfg.apply_variation turns it
into the env's reset events; the flags that set it are
scripts.variation_args's."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrayVariation:
    arm_shift_m: float = 0.0
    """Along each axis."""
    arm_turn_rad: float = 0.0
    """About the vertical."""
    cam_shift_m: float = 0.0
    """Along each axis."""
    cam_turn_rad: float = 0.0
    """About each of front_cam's axes."""
    tray_shift_m: float = 0.0
    """Along x and y."""
    tray_turn_rad: float = 0.0
    """About the vertical."""

    @property
    def moves_front_cam(self) -> bool:
        return bool(self.cam_shift_m or self.cam_turn_rad)


STILL = TrayVariation()
"""Nothing moves: the tray task's scene as layout.json lays it out."""
