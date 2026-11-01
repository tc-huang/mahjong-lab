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

"""Run in Isaac Lab's environment: Mahjong-Stand7TwosFaces-SO101-v1, two
environments without cameras, on pytest's --physics and --device. The
target is moved by hand, as no policy picks it up here."""

import pytest

pytest.importorskip("isaaclab_newton")

import numpy as np
import torch

from mahjong_lab.layout import read_grasp, read_layout, read_reach, read_stand
from mahjong_lab.runtime import task_cfg
from mahjong_lab.tasks.common.mdp.events import episode_term
from mahjong_lab.tasks.common.sampling import episode_rng
from mahjong_lab.tasks.stand.instruction import instruction
from mahjong_lab.tasks.stand.sampling import sampler
from mahjong_lab.tasks.stand.spec import stand_spec

TASK = "Mahjong-Stand7TwosFaces-SO101-v1"
NUM_ENVS = 2
SEED = 7
SPEC = stand_spec(7, "twos")
LAYOUT = read_layout()


@pytest.fixture(scope="module")
def stand(physics, device):
    from isaaclab.envs import ManagerBasedRLEnv

    env = ManagerBasedRLEnv(
        task_cfg(
            TASK,
            num_envs=NUM_ENVS,
            physics=physics,
            device=device,
            seed=SEED,
            cameras=False,
        )
    )
    try:
        obs, extras = env.reset()
        yield env, obs, extras
    finally:
        env.close()


def expected(env_index: int, episode: int):
    laying = sampler(SPEC, LAYOUT, read_reach(), read_grasp(), read_stand())
    return laying.sample(episode_rng(SEED, env_index, episode))


def hold(env):
    return env.scene["robot"].data.default_joint_pos.torch.clone()


def target_pose(env, env_index: int):
    tiles = env.scene["tiles"]
    body = int(episode_term(env).on_pad[env_index, 0])
    pose = torch.cat(
        [tiles.data.body_link_pos_w.torch, tiles.data.body_link_quat_w.torch], dim=-1
    )[env_index, body].clone()
    return body, pose


def place(env, env_index: int, xyz, quat=None) -> None:
    """The target's center to xyz in the scene's frame, at rest."""
    tiles = env.scene["tiles"]
    body, pose = target_pose(env, env_index)
    pose[:3] = (
        torch.tensor(xyz, dtype=pose.dtype, device=pose.device)
        + env.scene.env_origins[env_index]
    )
    if quat is not None:
        pose[3:] = torch.tensor(quat, dtype=pose.dtype, device=pose.device)
    tiles.write_body_pose_to_sim_index(
        body_poses=pose[None, None], body_ids=[body], env_ids=[env_index]
    )
    tiles.write_body_velocity_to_sim_index(
        body_velocities=torch.zeros(1, 1, 6, device=pose.device),
        body_ids=[body],
        env_ids=[env_index],
    )


def standing_quat() -> list[float]:
    """(x, y, z, w): on its end at the spot, its face toward the pan axis."""
    from scipy.spatial.transform import Rotation

    out = np.array(SPEC.spot_from_pan_m) / np.linalg.norm(SPEC.spot_from_pan_m)
    face = -np.array([*out, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    rot = np.column_stack([np.cross(up, face), up, face])
    return Rotation.from_matrix(rot).as_quat().tolist()


def test_reset_lays_out_the_stand_tasks_episode(stand):
    env, _, extras = stand
    tiles = env.scene["tiles"]
    on_pad = episode_term(env).on_pad
    pos = (tiles.data.body_link_pos_w.torch - env.scene.env_origins[:, None]).cpu()

    for e in range(NUM_ENVS):
        laid = expected(e, 0).tiles
        names = [tiles.body_names[i] for i in on_pad[e].tolist()]
        assert [n.rsplit("_", 1)[0] for n in names] == [t.face_id for t in laid]
        xy = pos[e, on_pad[e].cpu(), :2].numpy()
        assert np.allclose(xy, [t.xy for t in laid], atol=1e-6)
    assert extras["instruction"] == [
        instruction(expected(e, 0).target.face_id) for e in range(NUM_ENVS)
    ]


def test_holding_the_start_pose_ends_nothing(stand):
    env, _, _ = stand
    for _ in range(SPEC.dwell_steps + 1):
        _, _, terminated, truncated, _ = env.step(hold(env))
        assert not terminated.any() and not truncated.any()


def test_a_tile_stood_at_the_spot_succeeds_after_the_dwell(stand):
    env, _, _ = stand
    env.reset()
    spot = np.array(LAYOUT.pan_axis_xy) + np.array(SPEC.spot_from_pan_m)
    height = LAYOUT.table_top_z + LAYOUT.tile_size[1] / 2 + 0.0005
    place(env, 0, (spot[0], spot[1], height), standing_quat())
    ended = []
    for _ in range(SPEC.dwell_steps + 10):
        _, _, terminated, _, _ = env.step(hold(env))
        ended.append(terminated.tolist())
        if terminated.any():
            break

    assert ended[-1] == [True, False]
    assert env.termination_manager.get_term("success").tolist() == [True, False]
    assert len(ended) >= SPEC.dwell_steps


def test_a_tile_lifted_and_let_fall_is_dropped(stand):
    env, _, _ = stand
    env.reset()
    _, pose = target_pose(env, 1)
    laid = (pose[:3] - env.scene.env_origins[1]).tolist()
    place(env, 1, (laid[0], laid[1], laid[2] + 0.03))
    ended = []
    for _ in range(3 * SPEC.dwell_steps):
        _, _, terminated, _, _ = env.step(hold(env))
        ended.append(terminated.tolist())
        if terminated.any():
            break

    assert ended[-1] == [False, True]
    assert env.termination_manager.get_term("dropped").tolist() == [False, True]


def test_nudging_a_decoy_fails_only_its_environment(stand):
    env, _, _ = stand
    env.reset()
    tiles = env.scene["tiles"]
    body = int(episode_term(env).on_pad[0, -1])
    pose = torch.cat(
        [tiles.data.body_link_pos_w.torch, tiles.data.body_link_quat_w.torch], dim=-1
    )[0, body].clone()
    pose[0] += 2 * SPEC.max_corner_shift_m
    tiles.write_body_pose_to_sim_index(
        body_poses=pose[None, None], body_ids=[body], env_ids=[0]
    )

    _, _, terminated, _, _ = env.step(hold(env))

    assert terminated.tolist() == [True, False]
    assert env.termination_manager.get_term("pushed").tolist() == [True, False]
