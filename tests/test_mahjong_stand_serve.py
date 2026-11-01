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

"""Run in Isaac Lab's environment: the stand task as serve.py serves it to
lerobot-eval logs how far each episode got, on pytest's --physics and
--device. No policy stands the tile here: environment 0's target is stood
at the spot by hand, environment 1's is left where it was laid."""

import json

import pytest

pytest.importorskip("isaaclab_newton")

import numpy as np
import torch

from mahjong_lab.layout import read_layout
from mahjong_lab.runtime import task_cfg
from mahjong_lab.tasks.common.mdp.events import episode_term
from mahjong_lab.tasks.stand.spec import stand_spec

pytestmark = pytest.mark.sim

TASK = "Mahjong-Stand1RedFaces-SO101-v1"
SPEC = stand_spec(1, "red")
LAYOUT = read_layout()


def standing_quat() -> list[float]:
    """(x, y, z, w): on its end at the spot, its face toward the pan axis."""
    from scipy.spatial.transform import Rotation

    out = np.array(SPEC.spot_from_pan_m) / np.linalg.norm(SPEC.spot_from_pan_m)
    face = -np.array([*out, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    rot = np.column_stack([np.cross(up, face), up, face])
    return Rotation.from_matrix(rot).as_quat().tolist()


def stand_at_spot(env, env_index: int) -> None:
    """The target on its end at the spot, at rest."""
    tiles = env.scene["tiles"]
    body = int(episode_term(env).on_pad[env_index, 0])
    spot = np.array(LAYOUT.pan_axis_xy) + np.array(SPEC.spot_from_pan_m)
    height = LAYOUT.table_top_z + LAYOUT.tile_size[1] / 2 + 0.0005
    pose = torch.tensor(
        [spot[0], spot[1], height, *standing_quat()],
        dtype=torch.float32,
        device=env.device,
    )
    pose[:3] += env.scene.env_origins[env_index]
    tiles.write_body_pose_to_sim_index(
        body_poses=pose[None, None], body_ids=[body], env_ids=[env_index]
    )
    tiles.write_body_velocity_to_sim_index(
        body_velocities=torch.zeros(1, 1, 6, device=env.device),
        body_ids=[body],
        env_ids=[env_index],
    )


@pytest.fixture(scope="module")
def served(physics, device, mirabilis, tmp_path_factory):
    """The served env's episode rows, environment 0's once it succeeded and
    environment 1's then, and the last step's info."""
    from isaaclab.envs import ManagerBasedRLEnv

    from mahjong_lab.scripts.serve import StandVectorEnv

    log = tmp_path_factory.mktemp("serve") / "episodes.jsonl"
    cfg = task_cfg(
        TASK, num_envs=2, physics=physics, device=device, seed=3, mirabilis=mirabilis
    )
    env = ManagerBasedRLEnv(cfg)
    try:
        vector = StandVectorEnv(env, stratify=False, first_batch=0, log=log)
        obs, _ = vector.reset()
        hold = env.scene["robot"].data.default_joint_pos.torch.clone()
        stand_at_spot(env, 0)
        info = {}
        for _ in range(SPEC.dwell_steps + 10):
            obs, _, terminated, _, info = vector.step(hold)
            if terminated[0]:
                break
        vector._write(1, "time_out")
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        vector.close()
        yield obs, info, rows
    finally:
        env.close()


def test_observes_the_cameras_and_joints(served):
    obs, info, _ = served
    assert obs["agent_pos"].shape == (2, 6)
    assert set(obs["pixels"]) == {"front_cam", "gripper_cam"}
    assert info["is_success"].tolist() == [True, False]


def test_logs_the_tile_stood_at_the_spot(served):
    *_, rows = served
    stood = rows[0]
    assert stood["outcome"] == "success"
    assert stood["target"] == "dragon_red"
    assert stood["instruction"] == "Stand the Red Dragon tile up."
    assert stood["standing_steps"] >= SPEC.dwell_steps - 1
    assert stood["final_in_spot"]
    assert stood["final_spot_mm"] < 5
    assert stood["final_tilt_deg"] < SPEC.max_tilt_deg


def test_logs_the_tile_left_where_it_was_laid(served):
    *_, rows = served
    left = rows[1]
    assert left["outcome"] == "time_out"
    assert left["standing_steps"] == 0
    assert left["in_hand_steps"] == 0
    assert not left["final_in_spot"]
    assert left["final_spot_mm"] > SPEC.max_position_error_m * 1000
    assert abs(left["final_lift_mm"]) < 1


def test_names_the_stand_spot_not_a_pocket(served):
    *_, rows = served
    for row in rows:
        assert not any("pocket" in key or "seated" in key for key in row)
        assert {"min_spot_mm_lifted", "in_spot_steps"} <= set(row)
