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

"""Run in Isaac Lab's environment: serve.py's --record-dir keeps each
evaluated episode, and none of those that run on, unreported, in an
environment whose episode ended until the batch resets; on pytest's
--physics and --device."""

import pytest

pytest.importorskip("isaaclab_newton")

import h5py

from mahjong_lab.runtime import reach_cfg

pytestmark = pytest.mark.sim

SEED = 3


@pytest.fixture(scope="module")
def recorded(physics, device, mirabilis, tmp_path_factory):
    """The recorded episodes' (seed, env, episode) and lengths, and the
    episodes' time limit [steps], after two batches whose episodes time out
    within them, cut short to half a second: in the first, two more run on
    in each environment, one timing out too, before the batch resets."""
    from isaaclab.envs import ManagerBasedRLEnv

    from mahjong_lab.recorder import KeptRecorderManager, describe_files, recorder_cfg
    from mahjong_lab.scripts.serve import ReachVectorEnv
    from mahjong_lab.tasks.reach.instruction import instruction

    out = tmp_path_factory.mktemp("serve_record")
    cfg = reach_cfg(
        1, num_envs=2, physics=physics, device=device, seed=SEED, mirabilis=mirabilis
    )
    cfg.episode_length_s = 0.5
    env = ManagerBasedRLEnv(cfg)
    try:
        env.recorder_manager = KeptRecorderManager(
            recorder_cfg(out / "episodes.hdf5"), env
        )
        describe_files(env, physics, perturb=False, instruct=instruction)
        vector = ReachVectorEnv(env, stratify=False, first_batch=0, log=None)
        limit = env.max_episode_length
        for steps in (2 * limit + 5, limit + 5):
            obs, _ = vector.reset()
            for _ in range(steps):
                obs, *_ = vector.step(obs["agent_pos"])
    finally:
        env.close()
    episodes = []
    for name in ("episodes.hdf5", "episodes_failed.hdf5"):
        if (out / name).exists():
            with h5py.File(out / name, "r") as file:
                for demo in file["data"].values():
                    episode = tuple(demo["episode"][()].ravel().tolist())
                    episodes.append((episode, len(demo["actions"])))
    return sorted(episodes), limit


def test_each_evaluated_episode_is_recorded_whole(recorded):
    episodes, limit = recorded
    assert [length for _, length in episodes] == [limit] * 4


def test_none_run_on_after_an_episode_ended_is_recorded(recorded):
    episodes, _ = recorded
    # Episodes 1 and 2 of each environment ran on, unreported, in the first
    # batch; its reset began episode 3.
    assert [episode for episode, _ in episodes] == [
        (SEED, 0, 0),
        (SEED, 0, 3),
        (SEED, 1, 0),
        (SEED, 1, 3),
    ]
