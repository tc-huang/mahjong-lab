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

from mahjong_lab.faces import faces
from mahjong_lab.layout import read_layout, read_reach


@pytest.fixture(scope="module")
def layout():
    return read_layout()


def test_every_asset_it_names_exists(layout):
    assert layout.env_usd.is_file()
    assert layout.arm_usd.is_file()
    for face in faces():
        assert layout.tile_usd(face.id).is_file(), face.id


def test_the_pad_is_23_cm_out_from_the_pan_axis(layout):
    pad_x, pad_y = layout.pad.center_xy
    pan_x, pan_y = layout.pan_axis_xy

    assert pad_x - pan_x == pytest.approx(0.23)
    assert pad_y == pytest.approx(pan_y)
    assert layout.pad.top_z > layout.table_top_z


def test_tiles_are_22_by_29_by_17_mm(layout):
    assert layout.tile_size == pytest.approx((0.022, 0.029, 0.017))


def test_the_tray_zone_ends_at_the_pad(layout):
    near, far = layout.tray_zone_x
    pad_near = layout.pad.center_xy[0] - layout.pad.size_xy[0] / 2

    assert near < far
    assert far == pytest.approx(pad_near)


def test_every_tile_of_the_set_has_a_slot_off_the_pad(layout):
    assert len(layout.parking_slots) == sum(f.count for f in faces())
    assert len(set(layout.parking_slots)) == len(layout.parking_slots)
    assert all(z > layout.pad.top_z + 0.5 for _, _, z in layout.parking_slots)


def test_the_servo_model_is_physical(layout):
    servo = layout.arm_servo

    assert min(servo.kp, servo.damping, servo.armature, servo.forcerange) > 0
    assert 0 < servo.gripper_torque_fraction <= 1


def test_the_tip_is_the_jaw_end_10_cm_below_the_gripper_frame(layout):
    x, y, z = layout.fixed_jaw_tip_in_gripper

    assert -0.11 < z < -0.10
    assert abs(x) < 0.02 and abs(y) < 0.01


def test_the_reach_radius_covers_the_pad_center_not_beyond_its_corners(layout):
    pan = np.array(layout.pan_axis_xy)
    center = np.array(layout.pad.center_xy)
    half = np.array(layout.pad.size_xy) / 2
    corners = [center + half * (sx, sy) for sx in (-1, 1) for sy in (-1, 1)]
    radius = read_reach().radius_from_pan_axis

    assert np.linalg.norm(center - pan) < radius
    assert radius <= max(np.linalg.norm(c - pan) for c in corners)


def test_cameras_render_at_640_by_480(layout):
    assert layout.cameras.resolution == (640, 480)


def test_the_front_cam_stand_stands_beyond_the_pad_on_its_center_line(layout):
    lo, hi = layout.cameras.front_cam_stand.boxes["base"]
    pad_far = layout.pad.center_xy[0] + layout.pad.size_xy[0] / 2

    assert lo[0] > pad_far
    assert (lo[1] + hi[1]) / 2 == pytest.approx(layout.pad.center_xy[1])
