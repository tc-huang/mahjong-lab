import importlib.metadata
import importlib.util

import gymnasium as gym
import pytest

import env.mahjong.tasks  # noqa: F401
from env.mahjong.tasks.reach.config.so101 import task_id
from env.mahjong.tasks.reach.spec import MAX_TILES

NUM_TILES = range(1, MAX_TILES + 1)


def test_isaac_lab_finds_the_tasks_through_the_entry_point():
    points = importlib.metadata.entry_points(group="isaaclab.tasks")

    assert [p.value for p in points if p.name == "mahjong"] == ["env.mahjong.tasks"]


@pytest.mark.parametrize("num_tiles", NUM_TILES)
def test_every_number_of_tiles_has_a_task(num_tiles):
    spec = gym.spec(task_id(num_tiles))
    module, name = spec.kwargs["env_cfg_entry_point"].split(":")

    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert importlib.util.find_spec(module) is not None
    assert name == f"Reach{num_tiles}SO101EnvCfg"


@pytest.mark.parametrize("num_tiles", NUM_TILES)
def test_each_task_lays_its_number_of_tiles_out(num_tiles):
    pytest.importorskip("isaaclab_tasks")
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    cfg = load_cfg_from_registry(task_id(num_tiles), "env_cfg_entry_point")

    assert cfg.num_tiles == num_tiles
