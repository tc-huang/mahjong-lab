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

"""Run in Isaac Lab's environment: record Mahjong-Reach1-SO101-v1's first
successful episode, one environment with its cameras, on pytest's --physics
and --device, and read the file back."""

import json

import pytest

pytest.importorskip("isaaclab_newton")

import h5py
import numpy as np

from mahjong_lab.assets import SO101_JOINTS
from mahjong_lab.faces import faces, index
from mahjong_lab.layout import read_layout, read_reach
from mahjong_lab.recorder import describe_files, recorder_cfg
from mahjong_lab.runtime import reach_cfg
from mahjong_lab.scripted.bridge import episodes_ended
from mahjong_lab.scripted.reach_bridge import ReachExpert
from mahjong_lab.scripted.reach_policy import HOVER_HEIGHT_M, WAYPOINT_HEIGHT_M
from mahjong_lab.scripts.record import record_step
from mahjong_lab.tasks.common.sampling import Sampler, episode_rng
from mahjong_lab.tasks.reach.instruction import instruction
from mahjong_lab.tasks.reach.spec import ReachSpec

pytestmark = pytest.mark.sim

NUM_TILES = 1
SEED = 3


@pytest.fixture(scope="module")
def recorded(physics, device, mirabilis, tmp_path_factory):
    """The file's env_args and its one episode, as arrays."""
    from isaaclab.envs import ManagerBasedRLEnv

    path = tmp_path_factory.mktemp("recording") / "episodes.hdf5"
    cfg = reach_cfg(
        NUM_TILES,
        num_envs=1,
        physics=physics,
        device=device,
        seed=SEED,
        mirabilis=mirabilis,
    )
    cfg.recorders = recorder_cfg(path)
    env = ManagerBasedRLEnv(cfg)
    try:
        describe_files(env, physics, perturb=False, instruct=instruction)
        layout = read_layout()
        expert = ReachExpert(env, layout)
        recorder = env.recorder_manager
        env.reset()
        started_env_ids = list(range(env.num_envs))
        while recorder.exported_successful_episode_count < 1:
            new_plans = expert.reset(started_env_ids)
            terminated, truncated = record_step(env, expert, new_plans)
            started_env_ids = episodes_ended(terminated, truncated)
    finally:
        env.close()
    with h5py.File(path, "r") as file:
        data = file["data"]
        assert list(data) == ["demo_0"]
        demo = data["demo_0"]

        def read(group):
            return {
                key: read(item) if isinstance(item, h5py.Group) else item[()]
                for key, item in group.items()
            }

        return json.loads(data.attrs["env_args"]), dict(demo.attrs), read(demo)


def test_the_episode_succeeded(recorded):
    _, attrs, _ = recorded
    assert attrs["success"]


def test_every_step_has_the_state_acted_on_and_the_goals_sent(recorded):
    _, _, demo = recorded
    steps = len(demo["actions"])
    width, height = read_layout().cameras.resolution
    assert demo["actions"].shape == (steps, len(SO101_JOINTS))
    np.testing.assert_array_equal(demo["intended_actions"], demo["actions"])
    assert demo["obs"]["joint_pos"].shape == (steps, len(SO101_JOINTS))
    for camera in ("front_cam", "gripper_cam"):
        assert demo["obs"][camera].shape == (steps, height, width, 3)
        assert demo["obs"][camera].dtype == np.uint8
    assert demo["obs"]["front_cam"].any()


def test_every_step_has_the_tiles_poses_the_states_lack(recorded):
    _, _, demo = recorded
    steps = len(demo["actions"])
    poses, start = demo["tile_pose"], demo["initial_tile_pose"]
    assert poses.shape[0] == steps and poses.shape[2] == 7
    assert start.shape == (1, *poses.shape[1:])
    # A reach episode touches no tile: they end where they were laid.
    np.testing.assert_allclose(poses[-1, :, :3], start[0, :, :3], atol=1e-3)


def test_the_episode_names_the_tiles_it_laid_the_target_first(recorded):
    args, _, demo = recorded
    laid = demo["laid_tiles"]
    assert laid.shape == (1, NUM_TILES)
    assert args["tile_faces"][int(laid[0, 0])] == int(demo["target"].ravel()[0])


def test_the_episode_names_its_target_and_draws(recorded):
    args, _, demo = recorded
    sampler = Sampler(ReachSpec(num_tiles=NUM_TILES), read_layout(), read_reach())
    target = sampler.sample(episode_rng(SEED, 0, 0)).target.face_id
    assert demo["target"].ravel().tolist() == [index(target)]
    assert args["instructions"][index(target)] == instruction(target)
    assert demo["episode"].tolist() == [[SEED, 0, 0]]
    waypoint = float(demo["plan"]["waypoint_height"].ravel()[0])
    hover = float(demo["plan"]["hover_height"].ravel()[0])
    assert WAYPOINT_HEIGHT_M[0] <= waypoint <= WAYPOINT_HEIGHT_M[1]
    assert HOVER_HEIGHT_M[0] <= hover <= HOVER_HEIGHT_M[1]


def test_the_file_says_how_to_read_it(recorded):
    args, _, _ = recorded
    assert args["fps"] == 30
    assert args["sim_args"]["dt"] * args["sim_args"]["decimation"] == pytest.approx(
        1 / 30
    )
    assert args["joint_names"] == list(SO101_JOINTS)
    assert np.shape(args["joint_range"]) == (len(SO101_JOINTS), 2)
    assert args["cameras"] == ["front_cam", "gripper_cam"]
    assert len(args["instructions"]) == len(faces())
    assert args["task"] is None
    assert (args["num_tiles"], args["seed"]) == (NUM_TILES, SEED)
    assert (args["start_offset_deg"], args["perturb"]) == (0.0, False)
