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

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mahjong_lab.layout import read_layout

LAYOUT = read_layout()
RACK = LAYOUT.rack
PAD = LAYOUT.pad


def to_scene(point) -> np.ndarray:
    """A point in the rack's frame, in the scene's."""
    turn = Rotation.from_quat(RACK.pose.rot).as_matrix()
    return np.array(RACK.pose.pos) + turn @ np.array(point)


def test_the_rack_asset_exists_with_seven_slots():
    assert RACK.usd.is_file()
    assert RACK.slots == 7
    assert RACK.size[1] == pytest.approx(7 * 0.022 + 0.004 + 0.005)


def test_the_rack_stands_on_the_base_board_off_the_pads_minus_y_side():
    x, _, z = RACK.pose.pos
    _, size_y, _ = RACK.size

    assert x - LAYOUT.pan_axis_xy[0] == pytest.approx(0.080)
    assert z == pytest.approx(LAYOUT.table_top_z)
    assert to_scene((0.0, -size_y / 2, 0.0))[1] == pytest.approx(-0.040)
    assert to_scene((0.0, size_y / 2, 0.0))[1] == pytest.approx(-0.203)


def test_the_lip_faces_the_pad_and_the_back_wall_the_arm():
    size_x = RACK.size[0]
    lip = to_scene((-size_x / 2, 0.0, 0.0))
    back = to_scene((size_x / 2, 0.0, 0.0))
    pad_near = PAD.center_xy[0] - PAD.size_xy[0] / 2

    assert lip[0] > back[0]
    assert pad_near - lip[0] == pytest.approx(0.0305, abs=0.0005)


def test_the_stop_is_at_the_outer_end():
    stop = to_scene((0.0, RACK.stop_face_y, 0.0))
    open_end = to_scene((0.0, RACK.groove_y_range[0], 0.0))

    assert stop[1] < open_end[1] < 0
