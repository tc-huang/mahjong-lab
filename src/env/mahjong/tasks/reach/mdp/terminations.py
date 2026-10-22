"""How a reach episode ends, by success.judge."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils.math import matrix_from_quat, quat_apply

from env.mahjong.layout import read_layout
from env.mahjong.tasks.common.mdp.events import episode_term
from env.mahjong.tasks.reach.spec import reach_spec
from env.mahjong.tasks.reach.success import judge

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GRIPPER = "gripper"
"""The body the fixed jaw's tip is on."""


class reach_outcome(ManagerTermBase):
    """One of judge's outcomes, given as params["outcome"]: "success",
    "pushed" or "wrong_tile".

    Each outcome's term counts its own dwell; judge gives each the same
    inputs, so the counts agree. Success needs its dwell to lie wholly at or
    after the episode's judged_from step (common.mdp.events.lay_out).
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.spec = reach_spec(env.cfg.num_tiles, env.cfg.faces)
        self.layout = read_layout()
        self.robot = SceneEntityCfg("robot", body_names=[GRIPPER])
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
        )
        self.held = verdict.held_steps
        if outcome == "success":
            judged = (
                env.episode_length_buf >= episode.judged_from + self.spec.dwell_steps
            )
            return verdict.success & judged
        return getattr(verdict, outcome)
