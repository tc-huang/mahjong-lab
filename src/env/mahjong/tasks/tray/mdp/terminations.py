"""How a tray episode ends, by success.judge."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils.math import matrix_from_quat, quat_apply

from env.mahjong.layout import read_grasp, read_layout
from env.mahjong.tasks.common.mdp.events import episode_term
from env.mahjong.tasks.tray.pose import moving_tray_poses
from env.mahjong.tasks.tray.spec import tray_spec
from env.mahjong.tasks.tray.success import judge

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GRIPPER = "gripper"
"""The body the grasp point is on."""


class tray_outcome(ManagerTermBase):
    """One of judge's outcomes, given as params["outcome"]: "success",
    "pushed" or "dropped". Each outcome's term keeps its own counts; judge
    gives each the same inputs, so they agree."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.spec = tray_spec(env.cfg.num_tiles, env.cfg.faces)
        self.layout = read_layout()
        self.robot = SceneEntityCfg("robot", body_names=[GRIPPER])
        self.robot.resolve(env.scene)
        self.jaw = SceneEntityCfg("robot", joint_names=[GRIPPER])
        self.jaw.resolve(env.scene)
        self.grasp = torch.tensor(
            read_grasp().grasp_point_in_gripper, device=env.device
        )
        n = env.num_envs
        self.seated = torch.zeros(n, dtype=torch.long, device=env.device)
        self.loose = torch.zeros(n, dtype=torch.long, device=env.device)
        self.lifted = torch.zeros(n, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.seated[ids] = 0
        self.loose[ids] = 0
        self.lifted[ids] = False

    def __call__(self, env: ManagerBasedRLEnv, outcome: str) -> torch.Tensor:
        robot, tiles = env.scene["robot"], env.scene["tiles"]
        origins = env.scene.env_origins
        gripper = self.robot.body_ids[0]
        pos = robot.data.body_link_pos_w.torch[:, gripper]
        quat = robot.data.body_link_quat_w.torch[:, gripper]
        grasp_point = pos + quat_apply(quat, self.grasp.expand_as(pos)) - origins
        episode = episode_term(env)
        on_pad = episode.on_pad
        tile_pos = torch.gather(
            tiles.data.body_link_pos_w.torch, 1, on_pad[..., None].expand(-1, -1, 3)
        )
        tile_quat = torch.gather(
            tiles.data.body_link_quat_w.torch, 1, on_pad[..., None].expand(-1, -1, 4)
        )
        # The target was laid face up: its center is under its face's.
        laid_face = episode.laid_corners[:, 0].mean(dim=1)
        laid_pos = laid_face - laid_face.new_tensor(
            [0.0, 0.0, self.layout.tile_size[2] / 2]
        )
        tray_pos, tray_rot = moving_tray_poses(env)
        verdict = judge(
            self.spec,
            self.layout.tile_size,
            self.layout.tray,
            seated_steps=self.seated,
            loose_steps=self.loose,
            lifted=self.lifted,
            grasp_point=grasp_point,
            gripper=robot.data.joint_pos.torch[:, self.jaw.joint_ids[0]],
            tile_pos=tile_pos - origins[:, None],
            tile_rot=matrix_from_quat(tile_quat),
            laid_pos=laid_pos - origins,
            laid_corners=episode.laid_corners - origins[:, None, None],
            tray_pos=tray_pos,
            tray_rot=tray_rot,
        )
        self.seated, self.loose, self.lifted = (
            verdict.seated_steps,
            verdict.loose_steps,
            verdict.lifted,
        )
        return getattr(verdict, outcome)
