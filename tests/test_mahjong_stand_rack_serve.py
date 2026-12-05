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

"""Run in Isaac Lab's environment: the StandRack task as serve.py serves it
with --subtasks oracle prompts each environment with its subtask, on
pytest's --physics and --device. No policy lifts the tile here: environment
0's gripper is shut and its target raised by hand, environment 1's arm holds
still."""

import json

import pytest

pytest.importorskip("isaaclab_newton")

import torch

from mahjong_lab.runtime import task_cfg
from mahjong_lab.tasks.common.mdp.events import episode_term

pytestmark = pytest.mark.sim

TASK = "Mahjong-StandRack1RedFaces-SO101-v1"


def raise_target(env, env_index: int, by_m: float) -> None:
    """Environment env_index's target, by_m higher, at rest."""
    tiles = env.scene["tiles"]
    body = int(episode_term(env).on_pad[env_index, 0])
    pos = tiles.data.body_link_pos_w.torch[env_index, body].clone()
    quat = tiles.data.body_link_quat_w.torch[env_index, body].clone()
    pos[2] += by_m
    tiles.write_body_pose_to_sim_index(
        body_poses=torch.cat([pos, quat])[None, None],
        body_ids=[body],
        env_ids=[env_index],
    )
    tiles.write_body_velocity_to_sim_index(
        body_velocities=torch.zeros(1, 1, 6, device=env.device),
        body_ids=[body],
        env_ids=[env_index],
    )


@pytest.fixture(scope="module")
def served(physics, device, mirabilis, tmp_path_factory):
    """The tasks served before and after environment 0's lift, and the rows."""
    from isaaclab.envs import ManagerBasedRLEnv

    from data.lerobot_format import GRIPPER
    from mahjong_lab.scripts.serve import RackVectorEnv

    log = tmp_path_factory.mktemp("serve") / "episodes.jsonl"
    cfg = task_cfg(
        TASK, num_envs=2, physics=physics, device=device, seed=3, mirabilis=mirabilis
    )
    env = ManagerBasedRLEnv(cfg)
    try:
        vector = RackVectorEnv(env, stratify=False, first_batch=0, log=log)
        vector.subtasks = "oracle"
        vector.reset()
        before = vector.get_attr("task")
        hold = env.scene["robot"].data.default_joint_pos.torch.clone()
        hold = hold[:, vector.robot.joint_ids]
        vector.step(hold)
        shut = hold.clone()
        shut[0, GRIPPER] = float(vector.joint_range[GRIPPER, 0])
        vector.step(shut)
        raise_target(env, 0, 0.05)
        vector.step(shut)
        after = vector.get_attr("task")
        for env_id in (0, 1):
            vector._write(env_id, "time_out")
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        vector.close()
        yield before, after, rows
    finally:
        env.close()


def test_each_episode_starts_on_picking_its_tile(served):
    before, _, rows = served
    assert before == ("pick up the Red Dragon tile",) * 2
    assert rows[0]["instruction"] == "Put the Red Dragon tile in the rack."


def test_a_lifted_tile_moves_on_to_standing_it_up(served):
    _, after, rows = served
    assert after == (
        "stand the tile up at the stand spot",
        "pick up the Red Dragon tile",
    )
    assert rows[0]["final_subtask"] == 1 and rows[1]["final_subtask"] == 0
    assert rows[0]["subtask_steps"][:2] == [0, 3]
    assert rows[1]["subtask_steps"] == [0, -1, -1, -1, -1]
    assert rows[0]["subtasks"] == "oracle"
