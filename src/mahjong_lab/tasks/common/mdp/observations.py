"""What every mahjong task tells the policy beyond the arm and the cameras."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .events import episode_term

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def target_face(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The target's face, its index into faces(), (envs, 1)."""
    return episode_term(env).target_face[:, None].float()
