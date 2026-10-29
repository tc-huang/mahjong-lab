"""Run in Isaac Lab's environment: pxr's schema registry built before the
first env, as the scripted policies' kinematics build it reading the arm's
USD, leaves the tiles their colliders (runtime.register_ovphysx_schemas).
A file of its own, as its env is made while no other module's is open."""

import pytest

pytest.importorskip("isaaclab_newton")

from mahjong_lab.runtime import task_cfg

TASK = "Mahjong-Tray7TwosFaces-SO101-v1"


def test_the_tiles_stay_on_the_pad_after_a_model_read_from_usd(physics, device):
    from isaaclab.envs import ManagerBasedRLEnv
    from pxr import Usd

    Usd.SchemaRegistry()
    env = ManagerBasedRLEnv(
        task_cfg(
            TASK, num_envs=1, physics=physics, device=device, seed=4, cameras=False
        )
    )
    try:
        env.reset()
        hold = env.scene["robot"].data.default_joint_pos.torch.clone()
        for _ in range(3):
            _, _, terminated, truncated, _ = env.step(hold)
            assert not terminated.any() and not truncated.any()
    finally:
        env.close()
