"""What the tasks' bridges between an env and its scripted policy share
(reach_bridge, tray_bridge, stand_bridge, rack_bridge): the engine, the
arm's joint positions, servo goals as env's action, and which episodes a
step ended."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab_newton.physics import NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg

from mahjong_lab.assets import SO101_JOINTS

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def coulomb(env: ManagerBasedRLEnv) -> bool:
    """Whether the engine has the servo's Coulomb friction: Newton reads it
    from the arm's USD, and OvPhysX from newton:friction as the joints'
    friction efforts; Isaac Sim's PhysX does not."""
    return isinstance(env.cfg.sim.physics, (NewtonCfg, OvPhysxCfg))


def joint_positions(env: ManagerBasedRLEnv, env_ids: list[int]) -> np.ndarray:
    """(n, joints), in SO101_JOINTS' order."""
    robot = env.scene["robot"]
    joints = [robot.joint_names.index(j) for j in SO101_JOINTS]
    return robot.data.joint_pos.torch[env_ids][:, joints].cpu().numpy()


def env_action(env: ManagerBasedRLEnv, goals: np.ndarray) -> torch.Tensor:
    """A policy's servo goals, (envs, joints), as env's action, absolute
    joint positions in SO101_JOINTS' order."""
    return torch.tensor(goals, dtype=torch.float32, device=env.device)


def episodes_ended(terminated: torch.Tensor, truncated: torch.Tensor) -> list[int]:
    """The environments whose episode a step ended, from env.step's
    terminated and truncated; the env has reset them, so their next
    episodes have just begun."""
    return (terminated | truncated).cpu().nonzero().flatten().tolist()
