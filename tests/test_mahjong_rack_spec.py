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

import json
import math

import numpy as np
import pytest
import torch
from shapely.geometry import Polygon, box

from mahjong_lab.faces import face
from mahjong_lab.layout import read_layout, read_rack, read_stand
from mahjong_lab.tasks.common.spec import FACE_SETS
from mahjong_lab.tasks.rack.instruction import instruction
from mahjong_lab.tasks.rack.sampling import standing_rng, standing_start
from mahjong_lab.tasks.rack.spec import RackSpec, rack_spec
from mahjong_lab.tasks.stand.spec import StandSpec, stand_spec
from mahjong_lab.tasks.stand.success import Spot, standing

LAYOUT = read_layout()


def test_the_twos_and_red_specs_lay_one_tile_of_each_face():
    twos, red = rack_spec(7, "twos"), rack_spec(1, "red")

    assert (twos.num_tiles, twos.copies_per_face, twos.faces) == (
        7,
        1,
        FACE_SETS["twos"],
    )
    assert (red.num_tiles, red.copies_per_face, red.faces) == (1, 1, ("dragon_red",))


def test_standrack_runs_70_s_and_rack_25_s():
    assert rack_spec(7, "twos").episode_length_s == 70.0
    assert rack_spec(7, "twos", start_standing=True).episode_length_s == 25.0
    assert not rack_spec(1, "red").start_standing
    assert rack_spec(1, "red", start_standing=True).start_standing


def test_the_rack_spec_lays_out_and_stands_as_the_stand_spec():
    spec, stand = rack_spec(7, "twos"), stand_spec(7, "twos")

    assert isinstance(spec, StandSpec)
    for field in (
        "spot_from_pan_m",
        "keep_out_margin_m",
        "room_around_every_tile",
        "max_corner_shift_m",
        "lift_m",
        "in_hand_m",
        "dwell_s",
        "max_tilt_deg",
        "max_face_error_deg",
        "max_position_error_m",
        "height_tolerance_m",
    ):
        assert getattr(spec, field) == getattr(stand, field), field


def test_seated_is_judged_with_v0s_tolerances_for_one_tile():
    spec = RackSpec(num_tiles=1)

    assert spec.groove_slack_m == 0.0005
    assert spec.seat_height_tolerance_m == 0.0015
    assert spec.max_lean_error_deg == 4.0
    assert spec.max_face_yaw_error_deg == 10.0
    assert (spec.min_stop_gap_m, spec.max_stop_gap_m) == (-0.001, 0.002)
    assert spec.dwell_steps == 30


def test_the_standing_start_is_within_what_a_top_grasp_was_verified_for():
    spec = RackSpec(num_tiles=1, start_standing=True)
    assert (spec.start_offset_m, spec.start_yaw_deg) == (0.005, 10.0)
    spot_xy = read_stand().spot_xy
    spot = Spot(
        xy=spot_xy,
        pan_xy=LAYOUT.pan_axis_xy,
        floor_z=LAYOUT.table_top_z,
        room=read_stand().keep_out,
    )
    pan = np.array(LAYOUT.pan_axis_xy)

    for episode in range(50):
        start = standing_start(spec, LAYOUT, spot_xy, standing_rng(3, 1, episode))
        offset = np.array(start.center[:2]) - np.array(spot_xy)
        rot = start.rotation()
        to_arm = pan - np.array(start.center[:2])
        turn = math.atan2(
            rot[0, 2] * to_arm[1] - rot[1, 2] * to_arm[0], rot[:2, 2] @ to_arm
        )

        assert np.abs(offset).max() <= spec.start_offset_m
        assert abs(math.degrees(turn)) <= spec.start_yaw_deg + 1e-9
        assert start.center[2] == pytest.approx(
            LAYOUT.table_top_z + LAYOUT.tile_size[1] / 2
        )
        assert np.allclose(rot.T @ rot, np.eye(3)) and np.linalg.det(rot) > 0
        assert standing(
            spec,
            LAYOUT.tile_size,
            spot,
            torch.tensor([start.center]),
            torch.tensor(rot)[None],
        ).item()


def test_a_seed_reproduces_the_standing_start_and_episodes_differ():
    spec = RackSpec(num_tiles=1, start_standing=True)
    spot_xy = read_stand().spot_xy

    def draw(episode: int):
        return standing_start(spec, LAYOUT, spot_xy, standing_rng(0, 0, episode))

    assert draw(0) == draw(0)
    assert draw(0) != draw(1)


def test_the_instruction_names_the_tile_and_the_rack():
    assert instruction("dragon_red") == (
        f"Put the {face('dragon_red').name} tile in the rack."
    )


def test_the_racks_room_covers_its_footprint_and_more_off_the_pad():
    rack = read_rack()
    x, y, _ = LAYOUT.rack.pose.pos
    sx, sy, _ = LAYOUT.rack.size
    footprint = box(x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2)
    (cx, cy), (px, py) = LAYOUT.pad.center_xy, LAYOUT.pad.size_xy
    pad = box(cx - px / 2, cy - py / 2, cx + px / 2, cy + py / 2)
    room = Polygon(rack.keep_out)

    assert room.contains(footprint.buffer(0.02, join_style=2))
    assert room.intersection(pad).area < 1e-9
    assert len(rack.held_center_in_gripper) == 3
    assert 0 < rack.released_rad < 0.12


def test_reading_rack_json_takes_the_keys_it_needs_and_ignores_the_rest(tmp_path):
    (tmp_path / "rack.json").write_text(
        json.dumps(
            {
                "held_center_in_gripper_m": [0.0, 0.0, -0.1],
                "keep_out_m": [[0, 0], [1, 0], [1, 1]],
                "released_rad": 0.2,
                "episodes": 45,
                "carry_height_m": 0.05,
            }
        )
    )
    rack = read_rack(tmp_path)

    assert rack.held_center_in_gripper == (0.0, 0.0, -0.1)
    assert rack.keep_out == ((0, 0), (1, 0), (1, 1))
    assert rack.released_rad == 0.2
