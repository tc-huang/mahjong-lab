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

"""Run in Isaac Lab's environment, which has Newton."""

import pytest

pytest.importorskip("newton")

from mahjong_lab.layout import read_layout, read_reach
from mahjong_lab.scripted.kinematics import ArmKinematics
from mahjong_lab.scripts.check_reach import pan_distance, unreached


def test_no_collider_of_newtons_gripper_sits_below_the_tip():
    assert ArmKinematics(read_layout(), batch=1).tip_is_lowest()


@pytest.mark.sim
def test_the_tip_reaches_a_5_mm_grid_within_the_radius():
    # On a 20 mm grid, starting from a neighbor's pose no longer helps, and
    # one point within the radius the 1 mm grid reaches went unreached.
    missed = pan_distance(read_layout(), unreached(stride=5))

    assert (missed > read_reach().radius_from_pan_axis).all()
