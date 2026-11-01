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

"""Run in Isaac Lab's environment: record an episode of
Mahjong-Tray7TwosFaces-SO101-v1 with the tray policy, one environment with
its cameras, on pytest's --physics and --device, and read the file back.
The episode is cut to 4 s: under MuJoCo-Warp the place fails whatever the
policy does (scripts/mahjong/scene/tray.py), so it ends by time and goes to
the failed file, which holds what the successful one would."""

import json
import math

import pytest

pytest.importorskip("isaaclab_newton")

import h5py
import numpy as np

from mahjong_lab.assets import SO101_JOINTS
from mahjong_lab.faces import faces, index
from mahjong_lab.layout import read_grasp, read_layout, read_reach
from mahjong_lab.recorder import describe_files, recorder_cfg
from mahjong_lab.runtime import task_cfg
from mahjong_lab.scripted.grasp import TILTS
from mahjong_lab.tasks.common.sampling import episode_rng
from mahjong_lab.tasks.tray.instruction import instruction
from mahjong_lab.tasks.tray.sampling import sampler
from mahjong_lab.tasks.tray.spec import tray_spec

pytestmark = pytest.mark.sim

TASK = "Mahjong-Tray7TwosFaces-SO101-v1"
SEED = 5
EPISODE_S = 4.0


@pytest.fixture(scope="module")
def recorded(physics, device, mirabilis, tmp_path_factory):
    """The failed file's env_args and its one episode, as arrays."""
    from isaaclab.envs import ManagerBasedRLEnv

    from mahjong_lab.scripted.bridge import episodes_ended
    from mahjong_lab.scripted.tray_bridge import TrayExpert
    from mahjong_lab.scripts.record import record_step

    path = tmp_path_factory.mktemp("recording") / "episodes.hdf5"
    cfg = task_cfg(
        TASK, num_envs=1, physics=physics, device=device, seed=SEED, mirabilis=mirabilis
    )
    cfg.episode_length_s = EPISODE_S
    cfg.recorders = recorder_cfg(path)
    env = ManagerBasedRLEnv(cfg)
    try:
        describe_files(env, physics, False, instruction, {"target_radius_m": 0.2})
        layout = read_layout()
        expert = TrayExpert(env, layout)
        recorder = env.recorder_manager
        env.reset()
        started_env_ids = list(range(env.num_envs))
        while (
            recorder.exported_successful_episode_count
            + recorder.exported_failed_episode_count
            < 1
        ):
            new_plans = expert.reset(started_env_ids)
            terminated, truncated = record_step(env, expert, new_plans)
            started_env_ids = episodes_ended(terminated, truncated)
    finally:
        env.recorder_manager.close()
        env.close()
    written = path if path.exists() and _has_demo(path) else None
    written = written or path.with_name(f"{path.stem}_failed.hdf5")
    with h5py.File(written, "r") as file:
        data = file["data"]
        demo = data["demo_0"]

        def read(group):
            return {
                key: read(item) if isinstance(item, h5py.Group) else item[()]
                for key, item in group.items()
            }

        return json.loads(data.attrs["env_args"]), read(demo)


def _has_demo(path) -> bool:
    with h5py.File(path, "r") as file:
        return "data" in file and len(file["data"]) > 0


def test_every_step_has_the_state_acted_on_and_the_goals_sent(recorded):
    _, demo = recorded
    steps = len(demo["actions"])
    width, height = read_layout().cameras.resolution
    assert steps == round(EPISODE_S * 30)
    assert demo["actions"].shape == (steps, len(SO101_JOINTS))
    np.testing.assert_array_equal(demo["intended_actions"], demo["actions"])
    assert demo["obs"]["joint_pos"].shape == (steps, len(SO101_JOINTS))
    for camera in ("front_cam", "gripper_cam"):
        assert demo["obs"][camera].shape == (steps, height, width, 3)
        assert demo["obs"][camera].dtype == np.uint8


def test_the_episode_names_its_target_and_its_lean(recorded):
    args, demo = recorded
    spec = tray_spec(7, "twos")
    target = (
        sampler(spec, read_layout(), read_reach(), read_grasp())
        .sample(episode_rng(SEED, 0, 0))
        .target.face_id
    )
    assert demo["target"].ravel().tolist() == [index(target)]
    assert args["instructions"][index(target)] == instruction(target)
    assert demo["episode"].tolist() == [[SEED, 0, 0]]
    tilt = float(demo["plan"]["grasp_tilt"].ravel()[0])
    # float32 in the file
    assert any(math.isclose(tilt, t, abs_tol=1e-6) for t in TILTS)


def test_the_file_says_how_to_read_it(recorded):
    args, _ = recorded
    assert args["fps"] == 30
    assert args["joint_names"] == list(SO101_JOINTS)
    assert args["cameras"] == ["front_cam", "gripper_cam"]
    assert len(args["instructions"]) == len(faces())
    assert args["instructions"][0].startswith("Pick up the ")
    assert (args["num_tiles"], args["seed"]) == (7, SEED)
    assert args["target_radius_m"] == 0.2
