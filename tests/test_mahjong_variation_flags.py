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

import argparse
import math

import pytest

from mahjong_lab.scripts.variation_args import add_variation_args, variation
from mahjong_lab.tasks.tray.variation import STILL, TrayVariation


def parse(*argv: str) -> TrayVariation:
    parser = argparse.ArgumentParser()
    add_variation_args(parser)
    return variation(parser.parse_args(argv))


def test_no_flags_move_nothing():
    assert parse() == STILL
    assert not parse().moves_front_cam


def test_flags_read_in_meters_and_radians():
    v = parse(
        "--arm-shift-mm", "5", "--arm-turn-deg", "3",
        "--cam-shift-mm", "4", "--cam-turn-deg", "1",
        "--tray-shift-mm", "6", "--tray-turn-deg", "2",
    )  # fmt: skip

    assert v.arm_shift_m == pytest.approx(0.005)
    assert v.arm_turn_rad == pytest.approx(math.radians(3))
    assert v.cam_shift_m == pytest.approx(0.004)
    assert v.cam_turn_rad == pytest.approx(math.radians(1))
    assert v.tray_shift_m == pytest.approx(0.006)
    assert v.tray_turn_rad == pytest.approx(math.radians(2))


@pytest.mark.parametrize("flag", ["--cam-shift-mm", "--cam-turn-deg"])
def test_either_cam_flag_moves_front_cam(flag):
    assert parse(flag, "1").moves_front_cam


@pytest.mark.parametrize("flag", ["--arm-shift-mm", "--tray-turn-deg"])
def test_the_arms_and_trays_moves_leave_front_cam(flag):
    v = parse(flag, "1")

    assert v != STILL
    assert not v.moves_front_cam
