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

"""Run in Isaac Lab's environment: Mahjong-Reach7V0Faces-SO101-v1, two
environments, on pytest's --physics and --device."""

import pytest

pytest.importorskip("isaaclab_newton")

from mahjong_lab.runtime import make_reach_env
from mahjong_lab.tasks.common.mdp.events import episode_term
from mahjong_lab.tasks.common.spec import FACE_SETS

NUM_ENVS = 2


@pytest.fixture(scope="module")
def reach(physics, device, mirabilis):
    env = make_reach_env(
        7,
        num_envs=NUM_ENVS,
        physics=physics,
        device=device,
        seed=7,
        faces="v0",
        mirabilis=mirabilis,
    )
    try:
        env.reset()
        yield env
    finally:
        env.close()


def test_it_lays_one_tile_of_each_of_its_faces(reach):
    tiles = reach.scene["tiles"]
    on_pad = episode_term(reach).on_pad

    for e in range(NUM_ENVS):
        laid = [tiles.body_names[i].rsplit("_", 1)[0] for i in on_pad[e].tolist()]
        assert sorted(laid) == sorted(FACE_SETS["v0"])


def test_it_spawns_one_tile_per_face(reach):
    names = [n.rsplit("_", 1)[0] for n in reach.scene["tiles"].body_names]

    assert len(names) == len(set(names)) == 42
