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

import importlib.metadata
import importlib.util

import gymnasium as gym
import pytest

import mahjong_lab.tasks  # noqa: F401
from mahjong_lab.tasks.common.spec import FACE_SETS, MAX_TILES
from mahjong_lab.tasks.reach.config.so101 import task_id
from mahjong_lab.tasks.stand.config.so101 import TASK_IDS as STAND_TASK_IDS
from mahjong_lab.tasks.tray.config.so101 import TASK_IDS as TRAY_TASK_IDS

NUM_TILES = range(1, MAX_TILES + 1)


def test_isaac_lab_finds_the_tasks_through_the_entry_point():
    points = importlib.metadata.entry_points(group="isaaclab.tasks")

    assert [p.value for p in points if p.name == "mahjong"] == ["mahjong_lab.tasks"]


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


@pytest.mark.parametrize("faces", FACE_SETS)
def test_each_face_set_has_a_task_of_one_tile_per_face(faces):
    pytest.importorskip("isaaclab_tasks")
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    num_tiles = len(FACE_SETS[faces])
    cfg = load_cfg_from_registry(task_id(num_tiles, faces), "env_cfg_entry_point")

    assert (
        task_id(num_tiles, faces)
        == f"Mahjong-Reach{num_tiles}{faces.capitalize()}Faces-SO101-v1"
    )
    assert (cfg.num_tiles, cfg.faces) == (num_tiles, faces)


def test_the_tray_task_of_the_twos_set_is_registered():
    from mahjong_lab.tasks.tray.config.so101 import task_id as tray_task_id

    spec = gym.spec(tray_task_id(7, "twos"))
    module, name = spec.kwargs["env_cfg_entry_point"].split(":")

    assert spec.id == "Mahjong-Tray7TwosFaces-SO101-v1"
    assert importlib.util.find_spec(module) is not None
    assert name == "Tray7TwosFacesSO101EnvCfg"


def test_the_tray_task_spawns_the_tray_and_ends_as_the_tray_task():
    pytest.importorskip("isaaclab_tasks")
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    cfg = load_cfg_from_registry(
        "Mahjong-Tray7TwosFaces-SO101-v1", "env_cfg_entry_point"
    )

    assert cfg.num_tiles == 7 and cfg.faces == "twos"
    assert cfg.scene.tray is not None
    assert cfg.episode_length_s == 20.0
    assert {"success", "pushed", "dropped", "time_out"} <= set(vars(cfg.terminations))


def test_the_stand_task_of_the_twos_set_is_registered():
    from mahjong_lab.tasks.stand.config.so101 import task_id as stand_task_id

    spec = gym.spec(stand_task_id(7, "twos"))
    module, name = spec.kwargs["env_cfg_entry_point"].split(":")

    assert spec.id == "Mahjong-Stand7TwosFaces-SO101-v1"
    assert importlib.util.find_spec(module) is not None
    assert name == "Stand7TwosFacesSO101EnvCfg"


def test_the_stand_task_spawns_no_tray_and_ends_as_the_stand_task():
    pytest.importorskip("isaaclab_tasks")
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    cfg = load_cfg_from_registry(
        "Mahjong-Stand7TwosFaces-SO101-v1", "env_cfg_entry_point"
    )

    assert cfg.num_tiles == 7 and cfg.faces == "twos"
    assert cfg.scene.tray is None
    assert cfg.episode_length_s == 45.0
    assert {"success", "pushed", "dropped", "time_out"} <= set(vars(cfg.terminations))


@pytest.mark.parametrize(
    ("variant", "task"), [*TRAY_TASK_IDS.items(), *STAND_TASK_IDS.items()]
)
def test_each_listed_tray_and_stand_task_is_registered_with_its_tiles(variant, task):
    pytest.importorskip("isaaclab_tasks")
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")

    assert (cfg.num_tiles, cfg.faces) == variant
