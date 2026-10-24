"""Run in Isaac Lab's environment: Mahjong-Reach7V0Faces-SO101-v1, two
environments, on pytest's --physics and --device."""

import pytest

pytest.importorskip("isaaclab_newton")

from mahjong_lab.tasks.common.spec import FACE_SETS
from mahjong_lab.tools.runtime import make_env

NUM_ENVS = 2


@pytest.fixture(scope="module")
def reach(physics, device):
    env = make_env(
        7, num_envs=NUM_ENVS, physics=physics, device=device, seed=7, faces="v0"
    )
    try:
        env.reset()
        yield env
    finally:
        env.close()


def test_it_lays_one_tile_of_each_of_its_faces(reach):
    tiles = reach.scene["tiles"]
    on_pad = reach.event_manager.get_term_cfg("lay_out").func.on_pad

    for e in range(NUM_ENVS):
        laid = [tiles.body_names[i].rsplit("_", 1)[0] for i in on_pad[e].tolist()]
        assert sorted(laid) == sorted(FACE_SETS["v0"])


def test_it_spawns_one_tile_per_face(reach):
    names = [n.rsplit("_", 1)[0] for n in reach.scene["tiles"].body_names]

    assert len(names) == len(set(names)) == 42
