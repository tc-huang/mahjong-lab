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

"""Run in Isaac Lab's environment: the scripted policy over
Mahjong-Reach3-SO101-v1, two environments, on pytest's --physics and
--device, as is and with the arm started off rest and pushed off its
hover."""

import math

import numpy as np
import pytest

pytest.importorskip("isaaclab_newton")

from mahjong_lab.assets import SO101_JOINTS, SO101_REST_DEG
from mahjong_lab.layout import read_layout
from mahjong_lab.runtime import make_reach_env, outcome
from mahjong_lab.scripted.bridge import episodes_ended, joint_positions
from mahjong_lab.scripted.reach_bridge import ReachExpert
from mahjong_lab.tasks.reach.spec import ReachSpec

pytestmark = pytest.mark.sim

NUM_TILES = 3
NUM_ENVS = 2
SEED = 0
START_OFFSET_DEG = 5.0
REST = np.radians([SO101_REST_DEG[j] for j in SO101_JOINTS])


@pytest.fixture(scope="module")
def outcomes(physics, device):
    """How each environment's first episode ended."""
    layout = read_layout()
    env = make_reach_env(
        NUM_TILES,
        num_envs=NUM_ENVS,
        physics=physics,
        device=device,
        seed=SEED,
        cameras=False,
    )
    try:
        expert = ReachExpert(env, layout)
        ended: list[str | None] = [None] * NUM_ENVS
        env.reset()
        started_env_ids = list(range(NUM_ENVS))
        while None in ended:
            expert.reset(started_env_ids)
            taken_action = expert.pushed(expert.select_action())
            _, _, terminated, truncated, _ = env.step(taken_action)
            started_env_ids = episodes_ended(terminated, truncated)
            for e in started_env_ids:
                if ended[e] is None:
                    ended[e] = outcome(env, e)
        return ended
    finally:
        env.close()


def test_the_policy_succeeds_in_every_first_episode(outcomes):
    assert outcomes == ["success"] * NUM_ENVS


@pytest.fixture(scope="module")
def varied(physics, device):
    """Where each environment's arm starts after a reset, and how its next
    episode, pushed off its hover, ended: its outcome, its steps and the
    step its success was judged from."""
    layout = read_layout()
    env = make_reach_env(
        NUM_TILES,
        num_envs=NUM_ENVS,
        physics=physics,
        device=device,
        seed=SEED,
        cameras=False,
        start_offset_deg=START_OFFSET_DEG,
    )
    try:
        env.reset()
        starts = joint_positions(env, list(range(NUM_ENVS)))
        expert = ReachExpert(env, layout, perturb=True)
        ended: list[tuple[str, int, int] | None] = [None] * NUM_ENVS
        judged = [0] * NUM_ENVS
        env.reset()
        started_env_ids = list(range(NUM_ENVS))
        steps = 0
        while None in ended:
            new_plans = expert.reset(started_env_ids)
            taken_action = expert.pushed(expert.select_action())
            _, _, terminated, truncated, _ = env.step(taken_action)
            steps += 1
            if steps == 1:
                judged = [new_plans[e].judged_from for e in range(NUM_ENVS)]
            started_env_ids = episodes_ended(terminated, truncated)
            for e in started_env_ids:
                if ended[e] is None:
                    ended[e] = (outcome(env, e), steps, judged[e])
        return starts, ended
    finally:
        env.close()


def test_the_arm_starts_off_rest_within_the_offset(varied):
    starts, _ = varied
    offset = np.abs(starts - REST)

    assert offset.max() <= math.radians(START_OFFSET_DEG) + 1e-6
    assert (offset > 0).any(axis=1).all()
    assert not np.allclose(starts[0], starts[1])


def test_pushed_episodes_succeed_once_the_pushes_are_over(varied):
    _, ended = varied
    dwell = ReachSpec(num_tiles=NUM_TILES).dwell_steps

    for how, steps, judged_from in ended:
        assert how == "success"
        assert judged_from > 0
        assert steps >= judged_from + dwell
