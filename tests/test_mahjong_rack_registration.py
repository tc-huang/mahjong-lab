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

import importlib.util

import gymnasium as gym
import pytest

import mahjong_lab.tasks  # noqa: F401
from mahjong_lab.tasks.rack.config.so101 import TASKS, task_id

IDS = {
    ("StandRack", 7, "twos"): "Mahjong-StandRack7TwosFaces-SO101-v1",
    ("StandRack", 1, "red"): "Mahjong-StandRack1RedFaces-SO101-v1",
    ("Rack", 7, "twos"): "Mahjong-Rack7TwosFaces-SO101-v1",
    ("Rack", 1, "red"): "Mahjong-Rack1RedFaces-SO101-v1",
}


def test_the_four_rack_tasks_are_registered():
    assert {task: task_id(*task) for task in TASKS} == IDS


@pytest.mark.parametrize("task", list(IDS))
def test_each_rack_task_names_its_config(task):
    spec = gym.spec(IDS[task])
    module, name = spec.kwargs["env_cfg_entry_point"].split(":")
    kind, n, faces = task

    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert importlib.util.find_spec(module) is not None
    assert name == f"{kind}{n}{faces.capitalize()}FacesSO101EnvCfg"


@pytest.mark.parametrize("task", list(IDS))
def test_each_rack_task_spawns_the_rack_and_no_tray(task):
    pytest.importorskip("isaaclab_tasks")
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    cfg = load_cfg_from_registry(IDS[task], "env_cfg_entry_point")
    kind, n, faces = task

    assert (cfg.num_tiles, cfg.faces) == (n, faces)
    assert cfg.start_standing == (kind == "Rack")
    assert cfg.episode_length_s == (25.0 if kind == "Rack" else 70.0)
    assert cfg.scene.rack is not None and cfg.scene.tray is None
    assert {"success", "pushed", "dropped", "time_out"} <= set(vars(cfg.terminations))
