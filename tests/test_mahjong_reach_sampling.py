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

from collections import Counter

import numpy as np
import pytest
from shapely.geometry import Polygon

from mahjong_lab.faces import face
from mahjong_lab.layout import read_layout, read_reach
from mahjong_lab.tasks.common.sampling import Sampler, corners, episode_rng
from mahjong_lab.tasks.common.spec import FACE_SETS, MAX_TILES
from mahjong_lab.tasks.reach.spec import ReachSpec, reach_spec

SEEDS = range(200)


def episodes(num_tiles):
    sampler = Sampler(ReachSpec(num_tiles=num_tiles), read_layout(), read_reach())
    return [sampler.sample(episode_rng(seed, 0, 0)) for seed in SEEDS]


@pytest.fixture(scope="module", params=[1, 2, 5, MAX_TILES])
def laid(request):
    return request.param, episodes(request.param)


def test_it_lays_num_tiles_out(laid):
    num_tiles, eps = laid

    assert all(len(ep.tiles) == num_tiles for ep in eps)


def test_the_target_face_is_on_the_pad_once(laid):
    _, eps = laid

    for ep in eps:
        assert [t.face_id for t in ep.tiles].count(ep.target.face_id) == 1


def test_decoys_keep_to_the_tiles_spawned(laid):
    _, eps = laid
    spec = ReachSpec(num_tiles=1)

    for ep in eps:
        for face_id, n in Counter(t.face_id for t in ep.tiles).items():
            assert n <= min(face(face_id).count, spec.copies_per_face)


def test_every_corner_is_on_the_pad_and_within_reach(laid):
    _, eps = laid
    layout, radius = read_layout(), read_reach().radius_from_pan_axis
    low = np.array(layout.pad.center_xy) - np.array(layout.pad.size_xy) / 2
    high = np.array(layout.pad.center_xy) + np.array(layout.pad.size_xy) / 2

    for ep in eps:
        for t in ep.tiles:
            points = corners(layout, np.array(t.xy), t.yaw)
            assert (points >= low).all() and (points <= high).all()
            assert (np.hypot(*(points - layout.pan_axis_xy).T) <= radius).all()


def test_no_two_tiles_overlap(laid):
    _, eps = laid
    layout = read_layout()

    for ep in eps:
        shapes = [Polygon(corners(layout, np.array(t.xy), t.yaw)) for t in ep.tiles]
        for i, a in enumerate(shapes):
            for b in shapes[i + 1 :]:
                assert a.intersection(b).area < 1e-12


def test_a_seed_lays_the_same_tiles_out_again():
    sampler = Sampler(ReachSpec(num_tiles=MAX_TILES), read_layout(), read_reach())

    assert sampler.sample(episode_rng(7, 3, 2)) == sampler.sample(episode_rng(7, 3, 2))
    assert sampler.sample(episode_rng(7, 3, 2)) != sampler.sample(episode_rng(7, 3, 3))


def test_a_seed_lays_the_target_out_alike_whatever_the_number_of_tiles():
    targets = {n: [ep.target for ep in episodes(n)] for n in (1, 5, MAX_TILES)}

    assert targets[1] == targets[5] == targets[MAX_TILES]


@pytest.mark.parametrize("num_tiles", [0, MAX_TILES + 1])
def test_it_refuses_numbers_of_tiles_out_of_range(num_tiles):
    with pytest.raises(AssertionError):
        Sampler(ReachSpec(num_tiles=num_tiles), read_layout(), read_reach())


@pytest.mark.parametrize("faces", FACE_SETS)
def test_a_face_set_lays_each_of_its_faces_out_once(faces):
    face_set = FACE_SETS[faces]
    sampler = Sampler(reach_spec(len(face_set), faces), read_layout(), read_reach())
    eps = [sampler.sample(episode_rng(seed, 0, 0)) for seed in SEEDS]

    for ep in eps:
        assert sorted(t.face_id for t in ep.tiles) == sorted(face_set)
    assert {ep.target.face_id for ep in eps} == set(face_set)


def test_without_a_face_set_the_spec_is_the_default():
    assert reach_spec(5) == ReachSpec(num_tiles=5)
