"""Where each environment's tray stands, in the scene's frame, the
environment's origin taken off: where layout.json puts it, or a moving
tray's (TrayEnvCfg.tray_pose_range) where its reset moved it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from env.mahjong.layout import read_layout

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def tray_poses(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """Each tray's underside center, (n, 3), and rotation, (n, 3, 3)."""
    n = env.num_envs
    tray = env.scene.rigid_objects.get("tray")
    if tray is None:
        pos = torch.tensor(read_layout().tray.pose.pos, device=env.device)
        # layout.json's tray is square to the box.
        return pos.expand(n, 3), torch.eye(3, device=env.device).expand(n, 3, 3)
    from isaaclab.utils.math import matrix_from_quat

    pos = tray.data.root_link_pos_w.torch - env.scene.env_origins
    return pos, matrix_from_quat(tray.data.root_link_quat_w.torch)


def moving_tray_poses(
    env: ManagerBasedRLEnv,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """tray_poses for a moving tray, Nones for one that stays where
    layout.json puts it, as tasks.tray.success takes them."""
    if "tray" not in env.scene.rigid_objects:
        return None, None
    return tray_poses(env)
