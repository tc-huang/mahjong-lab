"""Run in Isaac Lab's environment: the tray task as serve.py serves it to
lerobot-eval, driven by the scripted tray policy, logs how far each episode
got, on pytest's --physics and --device. Under MuJoCo-Warp the place fails
(scripts/mahjong/scene/tray.py), so only the pick and the lift are
checked."""

import json

import pytest

pytest.importorskip("isaaclab_newton")

import numpy as np

from env.mahjong.tools.runtime import task_cfg

TASK = "Mahjong-Tray1RedFaces-SO101-v1"
STEPS = 150
"""Enough for the scripted pick to grasp and lift its tile."""


@pytest.fixture(scope="module")
def served(physics, device, tmp_path_factory):
    """The served env's episode rows after the scripted policy picked, and
    its diagnostics just before."""
    from isaaclab.envs import ManagerBasedRLEnv

    from env.mahjong.layout import read_layout
    from env.mahjong.scripted.tray_bridge import make_policy, place, replan
    from env.mahjong.tools.serve import TrayVectorEnv

    log = tmp_path_factory.mktemp("serve") / "episodes.jsonl"
    cfg = task_cfg(TASK, num_envs=2, physics=physics, device=device, seed=3)
    env = ManagerBasedRLEnv(cfg)
    try:
        vector = TrayVectorEnv(env, stratify=False, first_batch=0, log=log)
        obs, _ = vector.reset()
        layout = read_layout()
        policy = make_policy(env, layout)
        replan(env, layout, policy, [0, 1])
        for _ in range(STEPS):
            place(env, layout, policy)
            obs, _, _, _, info = vector.step(policy.act().taken)
        diag = {k: v.copy() for k, v in vector.diag.items()}
        for env_id in range(vector.num_envs):
            vector._write(env_id, "time_out")
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        yield obs, info, diag, rows
    finally:
        env.close()


def test_observes_the_cameras_and_joints(served):
    obs, info, _, _ = served
    assert obs["agent_pos"].shape == (2, 6)
    assert set(obs["pixels"]) == {"front_cam", "gripper_cam"}
    assert info["is_success"].shape == (2,)


def test_tracks_the_pick(served):
    _, _, diag, _ = served
    assert (diag["min_grasp_mm"] < 11).all()
    assert (diag["in_hand_steps"] > 0).all()
    assert (diag["max_lift_mm"] > 10).all()


def test_logs_each_episode(served):
    *_, rows = served
    assert [r["outcome"] for r in rows] == ["time_out", "time_out"]
    for row in rows:
        assert row["target"] == "dragon_red"
        assert row["instruction"].startswith("Pick up the Red Dragon tile")
        assert row["max_lift_mm"] > 10
        assert row["first_in_hand_step"] >= 0
        assert isinstance(row["final_in_pocket"], bool)
        assert not np.isnan(row["final_pocket_mm"])
