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

import math
from dataclasses import replace

import numpy as np
from shapely.geometry import Polygon

from mahjong_lab.layout import read_grasp, read_layout, read_reach, read_stand
from mahjong_lab.tasks.common.sampling import corners, episode_rng, rectangle
from mahjong_lab.tasks.stand.instruction import instruction
from mahjong_lab.tasks.stand.sampling import rooms, sampler, target_radius
from mahjong_lab.tasks.stand.spec import stand_spec

SEEDS = range(200)
SPEC = stand_spec(7, "twos")
LAYOUT = read_layout()
GRASP = read_grasp()
STAND = read_stand()
PAN = np.array(LAYOUT.pan_axis_xy)
ROOM = Polygon(STAND.keep_out)
EPISODES = [
    sampler(SPEC, LAYOUT, read_reach(), GRASP, STAND).sample(episode_rng(s, 0, 0))
    for s in SEEDS
]


def room(tile) -> Polygon:
    distance = float(np.hypot(*(np.array(tile.xy) - PAN)))
    table = rooms(SPEC, LAYOUT, GRASP)
    half = next((h for far, *h in table if distance < far), table[-1][1:])
    return Polygon(rectangle(np.array(half), np.array(tile.xy), tile.yaw))


def test_stand_json_was_measured_at_the_specs_spot():
    assert np.allclose(STAND.spot_xy, PAN + np.array(SPEC.spot_from_pan_m), atol=1e-9)


def test_the_target_lies_within_the_radius_the_policy_picks_from():
    radius = target_radius(SPEC, GRASP)
    for episode in EPISODES:
        target = episode.target
        reach = np.hypot(*(corners(LAYOUT, np.array(target.xy), target.yaw) - PAN).T)
        assert reach.max() <= radius + 1e-9


def test_the_target_lies_anywhere_the_arm_grasps_it():
    assert target_radius(SPEC, GRASP) == GRASP.radius_from_pan_axis
    reach = [np.hypot(*(np.array(e.target.xy) - PAN)) for e in EPISODES]
    assert max(reach) > 0.30


def test_no_tile_or_room_reaches_into_the_spots_room():
    for episode in EPISODES:
        for tile in episode.tiles:
            assert not room(tile).relate_pattern(ROOM, "2********")
            outline = Polygon(corners(LAYOUT, np.array(tile.xy), tile.yaw))
            assert not outline.relate_pattern(ROOM, "2********")


def test_the_instruction_names_the_target():
    assert instruction("dots_2") == "Stand the Two Dots tile up."


def test_a_varying_grasps_spread_grows_the_room_along_the_tile():
    spread = replace(SPEC, grasp_spread_m=0.006)
    for (far, x, y), (far2, x2, y2) in zip(
        rooms(SPEC, LAYOUT, GRASP), rooms(spread, LAYOUT, GRASP), strict=True
    ):
        assert far == far2 and y == y2
        assert math.isclose(x2 - x, 0.006, abs_tol=1e-9)


def test_the_red_dragon_alone_lies_clear_of_the_spots_room():
    laying = sampler(stand_spec(1, "red"), LAYOUT, read_reach(), GRASP, STAND)
    for s in range(50):
        episode = laying.sample(episode_rng(s, 0, 0))
        (tile,) = episode.tiles
        assert tile.face_id == episode.target.face_id == "dragon_red"
        outline = Polygon(corners(LAYOUT, np.array(tile.xy), tile.yaw))
        assert not outline.relate_pattern(ROOM, "2********")
