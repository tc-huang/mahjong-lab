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

"""Run in Isaac Lab's environment: Mahjong-Reach5-SO101-v1, two
environments, on pytest's --physics and --device."""

import pytest

pytest.importorskip("isaaclab_newton")

import numpy as np
import torch

from mahjong_lab.assets import SO101_JOINTS
from mahjong_lab.faces import index
from mahjong_lab.layout import read_layout, read_reach
from mahjong_lab.runtime import make_reach_env
from mahjong_lab.tasks.common.mdp.events import episode_term
from mahjong_lab.tasks.common.sampling import Sampler, episode_rng
from mahjong_lab.tasks.reach.instruction import instruction
from mahjong_lab.tasks.reach.spec import ReachSpec

NUM_TILES = 5
NUM_ENVS = 2
SEED = 7


@pytest.fixture(scope="module")
def reach(physics, device, mirabilis):
    env = make_reach_env(
        NUM_TILES,
        num_envs=NUM_ENVS,
        physics=physics,
        device=device,
        seed=SEED,
        mirabilis=mirabilis,
    )
    try:
        obs, extras = env.reset()
        yield env, obs, extras
    finally:
        env.close()


def expected(env_index: int, episode: int):
    sampler = Sampler(ReachSpec(num_tiles=NUM_TILES), read_layout(), read_reach())
    return sampler.sample(episode_rng(SEED, env_index, episode))


def test_reset_lays_each_environments_episode_out(reach):
    env, _, _ = reach
    tiles = env.scene["tiles"]
    on_pad = episode_term(env).on_pad
    pos = (tiles.data.body_link_pos_w.torch - env.scene.env_origins[:, None]).cpu()

    for e in range(NUM_ENVS):
        laid = expected(e, 0).tiles
        names = [tiles.body_names[i] for i in on_pad[e].tolist()]
        assert [n.rsplit("_", 1)[0] for n in names] == [t.face_id for t in laid]
        xy = pos[e, on_pad[e].cpu(), :2].numpy()
        assert np.allclose(xy, [t.xy for t in laid], atol=1e-6)


def test_the_tiles_left_over_stay_parked(reach):
    env, _, _ = reach
    tiles = env.scene["tiles"]
    on_pad = episode_term(env).on_pad
    z = tiles.data.body_link_pos_w.torch[..., 2].cpu()
    roof = read_layout().parking_slots[0][2]

    for e in range(NUM_ENVS):
        parked = [i for i in range(tiles.num_bodies) if i not in on_pad[e].tolist()]
        assert torch.allclose(z[e, parked], torch.tensor(roof), atol=1e-6)


def test_extras_carry_the_instruction_and_the_episode(reach):
    _, _, extras = reach

    assert extras["instruction"] == [
        instruction(expected(e, 0).target.face_id) for e in range(NUM_ENVS)
    ]
    assert extras["episode"].tolist() == [[SEED, e, 0] for e in range(NUM_ENVS)]


def test_the_policy_sees_the_joints_and_the_cameras(reach):
    _, obs, _ = reach
    width, height = read_layout().cameras.resolution

    assert obs["policy"].shape == (NUM_ENVS, len(SO101_JOINTS))
    for camera in ("front_cam", "gripper_cam"):
        assert obs["images"][camera].shape == (NUM_ENVS, height, width, 3)
        assert obs["images"][camera].dtype == torch.uint8


def test_reset_keeps_each_environments_target_face(reach):
    env, _, _ = reach
    target_face = episode_term(env).target_face

    assert target_face.tolist() == [
        index(expected(e, 0).target.face_id) for e in range(NUM_ENVS)
    ]


def test_holding_the_start_pose_ends_nothing(reach):
    env, _, _ = reach
    hold = env.scene["robot"].data.default_joint_pos.torch.clone()

    _, _, terminated, truncated, _ = env.step(hold)

    assert not terminated.any() and not truncated.any()


def test_the_next_episode_is_laid_out_anew(reach):
    env, _, _ = reach

    _, extras = env.reset()

    assert extras["episode"][:, 2].tolist() == [1] * NUM_ENVS
    assert extras["instruction"] == [
        instruction(expected(e, 1).target.face_id) for e in range(NUM_ENVS)
    ]


def test_nudging_a_laid_tile_fails_only_its_environment(reach):
    env, _, _ = reach
    env.reset()
    tiles = env.scene["tiles"]
    body = int(episode_term(env).on_pad[0, -1])
    pose = torch.cat(
        [tiles.data.body_link_pos_w.torch, tiles.data.body_link_quat_w.torch], dim=-1
    )[0, body].clone()
    pose[0] += 2 * ReachSpec(num_tiles=NUM_TILES).max_corner_shift_m
    tiles.write_body_pose_to_sim_index(
        body_poses=pose[None, None], body_ids=[body], env_ids=[0]
    )
    hold = env.scene["robot"].data.default_joint_pos.torch.clone()

    _, _, terminated, _, _ = env.step(hold)

    assert terminated.tolist() == [True, False]
    assert env.termination_manager.get_term("pushed").tolist() == [True, False]
