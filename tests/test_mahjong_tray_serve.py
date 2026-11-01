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

"""Run in Isaac Lab's environment: the tray task as serve.py serves it to
lerobot-eval, driven by the scripted tray policy, logs how far each episode
got, on pytest's --physics and --device. Under MuJoCo-Warp the place fails
(scripts/mahjong/scene/tray.py), so only the pick and the lift are
checked."""

import json

import pytest

pytest.importorskip("isaaclab_newton")

import numpy as np

from mahjong_lab.runtime import task_cfg

pytestmark = pytest.mark.sim

TASK = "Mahjong-Tray1RedFaces-SO101-v1"
STEPS = 150
"""Enough for the scripted pick to grasp and lift its tile."""
TRACE_EVERY = 50


@pytest.fixture(scope="module")
def served(physics, device, mirabilis, tmp_path_factory):
    """The served env's episode rows after the scripted policy picked, its
    diagnostics just before, and its trace."""
    from isaaclab.envs import ManagerBasedRLEnv

    from mahjong_lab.layout import read_layout
    from mahjong_lab.scripted.bridge import coulomb
    from mahjong_lab.scripted.tray_bridge import place, replan
    from mahjong_lab.scripted.tray_policy import TrayPolicy
    from mahjong_lab.scripts.serve import TrayVectorEnv

    log = tmp_path_factory.mktemp("serve") / "episodes.jsonl"
    cfg = task_cfg(
        TASK, num_envs=2, physics=physics, device=device, seed=3, mirabilis=mirabilis
    )
    env = ManagerBasedRLEnv(cfg)
    try:
        vector = TrayVectorEnv(
            env, stratify=False, first_batch=0, log=log, trace_every=TRACE_EVERY
        )
        obs, _ = vector.reset()
        layout = read_layout()
        policy = TrayPolicy(layout, env.num_envs, coulomb(env))
        replan(env, layout, policy, [0, 1])
        for _ in range(STEPS):
            place(env, layout, policy)
            obs, _, _, _, info = vector.step(policy.select_action())
        diag = {k: v.copy() for k, v in vector.diag.items()}
        for env_id in range(vector.num_envs):
            vector._write(env_id, "time_out")
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        vector.close()
        trace = dict(np.load(log.parent / "trace" / "batch000.npz"))
        yield obs, info, diag, rows, trace
    finally:
        env.close()


def test_observes_the_cameras_and_joints(served):
    obs, info, *_ = served
    assert obs["agent_pos"].shape == (2, 6)
    assert set(obs["pixels"]) == {"front_cam", "gripper_cam"}
    assert info["is_success"].shape == (2,)


def test_tracks_the_pick(served):
    _, _, diag, *_ = served
    assert (diag["min_grasp_mm"] < 11).all()
    assert (diag["in_hand_steps"] > 0).all()
    assert (diag["max_lift_mm"] > 10).all()


def test_logs_each_episode(served):
    _, _, _, rows, _ = served
    assert [r["outcome"] for r in rows] == ["time_out", "time_out"]
    for row in rows:
        assert row["target"] == "dragon_red"
        assert row["instruction"].startswith("Pick up the Red Dragon tile")
        assert row["max_lift_mm"] > 10
        assert row["first_in_hand_step"] >= 0
        assert isinstance(row["final_in_pocket"], bool)
        assert not np.isnan(row["final_pocket_mm"])


def test_traces_the_batch(served):
    *_, trace = served
    assert trace["states"].shape == (STEPS + 1, 2, 6)
    assert trace["actions"].shape == (STEPS, 2, 6)
    assert trace["active"].all()
    assert trace["frame_steps"].tolist() == list(range(0, STEPS + 1, TRACE_EVERY))
    assert trace["front_cam"].shape[:2] == (STEPS // TRACE_EVERY + 1, 2)
    assert trace["gripper_cam"].dtype == np.uint8
    assert len(trace["instructions"]) == 2
