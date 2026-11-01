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

from itertools import pairwise

import numpy as np
import pytest
from shapely.geometry import Polygon

from mahjong_lab.layout import read_grasp, read_layout, read_reach
from mahjong_lab.tasks.common.sampling import corners, episode_rng, rectangle
from mahjong_lab.tasks.tray.instruction import instruction
from mahjong_lab.tasks.tray.sampling import rooms, sampler, target_radius, tray_outline
from mahjong_lab.tasks.tray.spec import TraySpec, tray_spec

SEEDS = range(200)
LAYOUT = read_layout()
GRASP = read_grasp()
PAN = np.array(LAYOUT.pan_axis_xy)


def episodes(spec):
    laying = sampler(spec, LAYOUT, read_reach(), GRASP)
    return [laying.sample(episode_rng(seed, 0, 0)) for seed in SEEDS]


@pytest.fixture(scope="module", params=[TraySpec(num_tiles=5), tray_spec(7, "twos")])
def laid(request):
    return request.param, episodes(request.param)


def room(spec, tile) -> Polygon:
    """The room the spec keeps around tile, by its distance from the pan
    axis."""
    distance = float(np.hypot(*(np.array(tile.xy) - PAN)))
    table = rooms(spec, LAYOUT, GRASP)
    half = next((h for far, *h in table if distance < far), table[-1][1:])
    return Polygon(rectangle(np.array(half), np.array(tile.xy), tile.yaw))


def outline(tile) -> Polygon:
    return Polygon(corners(LAYOUT, np.array(tile.xy), tile.yaw))


def test_the_room_holds_the_jaws_and_the_sliding_tile():
    spec = tray_spec(7, "twos")
    width, height, _ = LAYOUT.tile_size
    for (_, half_x, half_y), (_, jaws_x, jaws_y) in zip(
        rooms(spec, LAYOUT, GRASP), GRASP.keep_out_by_distance, strict=True
    ):
        assert half_x >= jaws_x + spec.keep_out_margin_m
        assert half_x >= width / 2 + GRASP.tile_slide + spec.keep_out_margin_m
        assert half_y >= max(jaws_y, height / 2) + spec.keep_out_margin_m


def test_the_room_never_shrinks_outward():
    table = rooms(tray_spec(7, "twos"), LAYOUT, GRASP)
    assert all(a[1] <= b[1] and a[2] <= b[2] for a, b in pairwise(table))


def test_the_target_lies_where_the_arm_grasps_it(laid):
    spec, eps = laid
    radius = target_radius(spec, GRASP)
    for ep in eps:
        points = corners(LAYOUT, np.array(ep.target.xy), ep.target.yaw)
        assert (np.hypot(*(points - PAN).T) <= radius).all()


def test_no_room_holds_another_tile_or_the_tray(laid):
    spec, eps = laid
    tray = tray_outline(LAYOUT)
    for ep in eps:
        for tile in ep.tiles if spec.room_around_every_tile else ep.tiles[:1]:
            kept = room(spec, tile)
            assert not kept.relate_pattern(tray, "2********")
            for other in ep.tiles:
                if other is not tile:
                    assert not kept.relate_pattern(outline(other), "2********")


def test_it_still_lays_num_tiles_out(laid):
    spec, eps = laid
    assert all(len(ep.tiles) == spec.num_tiles for ep in eps)


def test_the_instruction_names_the_target():
    assert (
        instruction("dots_2") == "Pick up the Two Dots tile and place it in the tray."
    )


def test_a_moving_trays_footprint_grows_by_its_spread():
    layout = read_layout()
    still, grown = tray_outline(layout), tray_outline(layout, 0.006)
    x0, y0, x1, y1 = still.bounds
    gx0, gy0, gx1, gy1 = grown.bounds
    assert np.allclose([x0 - gx0, y0 - gy0, gx1 - x1, gy1 - y1], 0.006)
