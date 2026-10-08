"""How a reach episode ends, by success.judge."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils.math import matrix_from_quat, quat_apply

from env.mahjong.assets import SO101_JOINTS
from env.mahjong.layout import read_layout
from env.mahjong.tasks.reach.spec import reach_spec
from env.mahjong.tasks.reach.success import judge

from .events import episode_term

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GRIPPER = "gripper"
"""The body the fixed jaw's tip is on."""


class reach_outcome(ManagerTermBase):
    """One of judge's outcomes, given as params["outcome"]: "success",
    "pushed" or "wrong_tile".

    Each outcome's term counts its own dwell; judge gives each the same
    inputs, so the counts agree.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.spec = reach_spec(env.cfg.num_tiles, env.cfg.faces)
        self.layout = read_layout()
        self.robot = SceneEntityCfg(
            "robot", joint_names=list(SO101_JOINTS), body_names=[GRIPPER]
        )
        self.robot.resolve(env.scene)
        self.tip = torch.tensor(self.layout.fixed_jaw_tip_in_gripper, device=env.device)
        self.held = torch.zeros(
            env.num_envs, self.spec.num_tiles, dtype=torch.long, device=env.device
        )

    def reset(self, env_ids=None):
        self.held[slice(None) if env_ids is None else env_ids] = 0

    def __call__(self, env: ManagerBasedRLEnv, outcome: str) -> torch.Tensor:
        robot, tiles = env.scene["robot"], env.scene["tiles"]
        gripper = self.robot.body_ids[0]
        pos = robot.data.body_link_pos_w.torch[:, gripper]
        quat = robot.data.body_link_quat_w.torch[:, gripper]
        tip = pos + quat_apply(quat, self.tip.expand_as(pos))
        episode = episode_term(env)
        on_pad = episode.on_pad
        tile_pos = torch.gather(
            tiles.data.body_link_pos_w.torch, 1, on_pad[..., None].expand(-1, -1, 3)
        )
        tile_quat = torch.gather(
            tiles.data.body_link_quat_w.torch, 1, on_pad[..., None].expand(-1, -1, 4)
        )
        verdict = judge(
            self.spec,
            self.layout.tile_size,
            held_steps=self.held,
            tip=tip,
            tile_pos=tile_pos,
            tile_rot=matrix_from_quat(tile_quat),
            laid_corners=episode.laid_corners,
            joint_vel=robot.data.joint_vel.torch[:, self.robot.joint_ids],
        )
        self.held = verdict.held_steps
        return getattr(verdict, outcome)
