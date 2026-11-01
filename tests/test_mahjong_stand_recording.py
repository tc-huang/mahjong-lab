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
Mahjong-Stand1RedFaces-SO101-v1 as record.py --task stand --detour --vary
--start-still does, one environment with its cameras, on pytest's --physics
and --device, and read the file back. The episode is cut to 4 s, before
the tile stands, so it ends by time and goes to the failed file, which
holds what the successful one would."""

import json
from dataclasses import replace

import pytest

pytest.importorskip("isaaclab_newton")

import h5py
import numpy as np

from mahjong_lab.assets import SO101_JOINTS
from mahjong_lab.faces import index
from mahjong_lab.layout import read_layout
from mahjong_lab.scripted.grasp import (
    PICK_HOVER,
    TILE_OFF_FIXED_JAW,
    TILE_OFF_FIXED_JAW_RANGE,
)
from mahjong_lab.scripted.moves import (
    APPROACH_SPEED,
    APPROACH_SPEED_RANGE,
    PICK_HOVER_RANGE,
)
from mahjong_lab.scripts.record import (
    RecordOptions,
    create_env_cfg,
    describe_chunk_files,
    record_step,
    scripted_expert,
)
from mahjong_lab.tasks.stand.instruction import instruction

pytestmark = pytest.mark.sim

SEED = 5
EPISODE_S = 4.0
STILL = 10
OPTIONS = RecordOptions(
    task="stand",
    faces="red",
    start_offset_deg=5.0,
    detour=True,
    vary=True,
    start_still_steps=STILL,
)


@pytest.fixture(scope="module")
def recorded(physics, device, mirabilis, tmp_path_factory):
    """The failed file's env_args and its one episode, as arrays."""
    from isaaclab.envs import ManagerBasedRLEnv

    from mahjong_lab.recorder import recorder_cfg
    from mahjong_lab.scripted.bridge import episodes_ended
    from mahjong_lab.scripted.grasp import grasp
    from mahjong_lab.scripted.kinematics import ArmKinematics

    path = tmp_path_factory.mktemp("recording") / "episodes.hdf5"
    cfg = create_env_cfg(
        1, 1, physics, device, SEED, replace(OPTIONS, mirabilis=mirabilis)
    )
    cfg.episode_length_s = EPISODE_S
    cfg.recorders = recorder_cfg(path)
    env = ManagerBasedRLEnv(cfg)
    try:
        # As record.py's record_chunk records.
        describe_chunk_files(env, 1, physics, OPTIONS)
        expert = scripted_expert(env, OPTIONS)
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
    layout = read_layout()
    nominal_x = grasp(layout, ArmKinematics(layout, batch=1)).point[0]
    with h5py.File(path.with_name(f"{path.stem}_failed.hdf5"), "r") as file:
        data = file["data"]

        def read(group):
            return {
                key: read(item) if isinstance(item, h5py.Group) else item[()]
                for key, item in group.items()
            }

        return json.loads(data.attrs["env_args"]), read(data["demo_0"]), nominal_x


def test_every_step_has_the_goals_sent_and_the_start_holds_still(recorded):
    _, demo, _ = recorded
    steps = len(demo["actions"])
    assert steps == round(EPISODE_S * 30)
    assert demo["actions"].shape == (steps, len(SO101_JOINTS))
    np.testing.assert_array_equal(demo["intended_actions"], demo["actions"])
    start = demo["actions"][:STILL]
    np.testing.assert_array_equal(start, np.repeat(start[:1], STILL, 0))
    assert np.abs(demo["actions"][STILL] - start[0]).max() > 0


def test_the_episode_records_its_first_picks_draws(recorded):
    _, demo, nominal_x = recorded
    plan = demo["plan"]
    assert demo["target"].ravel().tolist() == [index("dragon_red")]
    assert plan["pick_detour"].shape == (1, 4)
    off = float(plan["grasp_x"].ravel()[0]) - nominal_x + TILE_OFF_FIXED_JAW
    hover = float(plan["hover"].ravel()[0])
    speed = float(plan["approach_speed"].ravel()[0])
    drawn = (
        (off, TILE_OFF_FIXED_JAW_RANGE, 1e-6),
        (hover, PICK_HOVER_RANGE, 6e-4),
        (speed, APPROACH_SPEED_RANGE, 1e-6),
    )
    # The stand grasp draws them; a tray grasp off the pad is not varied.
    nominal = np.allclose(
        [off, hover, speed], [TILE_OFF_FIXED_JAW, PICK_HOVER, APPROACH_SPEED], atol=1e-6
    )
    assert nominal or all(lo - tol <= v <= hi + tol for v, (lo, hi), tol in drawn)


def test_the_file_says_how_the_demonstrations_were_made(recorded):
    args, _, _ = recorded
    assert args["instructions"][index("dragon_red")] == instruction("dragon_red")
    assert (args["num_tiles"], args["seed"]) == (1, SEED)
    assert args["detour"] and args["vary"]
    assert args["start_still_steps"] == STILL
    assert args["start_offset_deg"] == 5.0
    assert not args["perturb"]
