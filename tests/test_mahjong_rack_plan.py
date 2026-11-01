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

"""Run where Newton is: the rack policy's plans from a tile standing at the
stand spot, off as far as a top grasp was checked for, plainly, detouring
and varying (scripts/check_rack.plan)."""

import numpy as np
import pytest

pytest.importorskip("newton")

from mahjong_lab.layout import read_layout
from mahjong_lab.scripted.rack_policy import SLIDE_IN, SLIDE_PRESS, groove
from mahjong_lab.scripts.check_rack import EPISODES, STILL_STEPS, plan


@pytest.mark.sim
@pytest.mark.parametrize("mode", ["plain", "detour", "vary"])
def test_every_standing_tile_is_planned_into_the_rack(mode):
    seconds, failures, still = plan(mode)
    assert not failures
    assert len(seconds) == EPISODES
    # Holds no longer than the tray policy's best demonstrations do.
    assert still <= STILL_STEPS


def test_the_slide_runs_toward_the_stop_along_the_groove():
    rack = groove(read_layout())
    # The rack is turned a half turn: its stop, at its own +y, lies toward
    # the scene's -y, the outer end, front_cam's left.
    assert rack.to_stop[1] == pytest.approx(-1.0)
    upright = np.column_stack([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    stop = rack.rack.stop_face_y
    seated = rack.set_down(upright, stop - SLIDE_IN)
    local = rack.rot.T @ (seated - rack.pos)
    width = rack.tile_size[0]
    # Set down SLIDE_IN short of the stop; the slide aims SLIDE_PRESS past.
    assert local[1] + width / 2 == pytest.approx(stop - SLIDE_IN)
    slid = local[1] + width / 2 + SLIDE_IN + SLIDE_PRESS
    assert slid - stop == pytest.approx(SLIDE_PRESS)
