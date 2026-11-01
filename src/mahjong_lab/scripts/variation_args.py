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

"""The flags that set how far a tray task's scene moves per episode, which
record.py, run_tray.py, dagger.py and serve.py share, and the
tasks.tray.variation.TrayVariation they set."""

import argparse
import math

from mahjong_lab.tasks.tray.variation import TrayVariation


def add_variation_args(parser: argparse.ArgumentParser) -> None:
    """Add --arm-shift-mm, --arm-turn-deg, --cam-shift-mm, --cam-turn-deg,
    --tray-shift-mm and --tray-turn-deg, which variation reads."""
    group = parser.add_argument_group("the tray task's scene moves, per episode")
    for flag, what in (
        ("--arm-shift-mm", "move the arm's base up to this far along each axis"),
        ("--arm-turn-deg", "turn the arm's base up to this far about the vertical"),
        ("--cam-shift-mm", "move front_cam up to this far along each axis"),
        ("--cam-turn-deg", "turn front_cam up to this far about each of its axes"),
        ("--tray-shift-mm", "move the tray up to this far along x and y"),
        ("--tray-turn-deg", "turn the tray up to this far about the vertical"),
    ):
        group.add_argument(flag, type=float, default=0.0, help=what)


def variation(args: argparse.Namespace) -> TrayVariation:
    """The variation add_variation_args' flags set, in meters and radians."""
    return TrayVariation(
        arm_shift_m=args.arm_shift_mm / 1000,
        arm_turn_rad=math.radians(args.arm_turn_deg),
        cam_shift_m=args.cam_shift_mm / 1000,
        cam_turn_rad=math.radians(args.cam_turn_deg),
        tray_shift_m=args.tray_shift_mm / 1000,
        tray_turn_rad=math.radians(args.tray_turn_deg),
    )
