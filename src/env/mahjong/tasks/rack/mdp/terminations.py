"""How a rack episode ends, by success.judge."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils.math import matrix_from_quat, quat_apply

from env.mahjong.layout import read_grasp, read_layout, read_rack, read_stand
from env.mahjong.tasks.rack.spec import rack_spec
from env.mahjong.tasks.rack.success import RackSite, judge
from env.mahjong.tasks.reach.mdp.events import episode_term
from env.mahjong.tasks.stand.success import Spot

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GRIPPER = "gripper"
"""The body the grasps' held centers are on, and the jaw's joint."""


class rack_outcome(ManagerTermBase):
    """One of judge's outcomes, given as params["outcome"]: "success",
    "pushed" or "dropped". Each outcome's term keeps its own counts; judge
    gives each the same inputs, so they agree."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        rack = read_rack()
        self.spec = rack_spec(env.cfg.num_tiles, env.cfg.faces, env.cfg.start_standing)
        self.layout = read_layout()
        stand = read_stand()
        pan = np.array(self.layout.pan_axis_xy)
        spot = pan + np.array(self.spec.spot_from_pan_m)
        assert np.allclose(spot, stand.spot_xy, atol=1e-6), (
            "stand.json was measured at another spot; rerun tools/check_stand_tile.py"
        )
        self.spot = Spot(
            xy=(float(spot[0]), float(spot[1])),
            pan_xy=self.layout.pan_axis_xy,
            floor_z=self.layout.table_top_z,
            room=stand.keep_out,
        )
        self.site = RackSite(
            rack=self.layout.rack, released_rad=rack.released_rad, room=rack.keep_out
        )
        self.robot = SceneEntityCfg("robot", body_names=[GRIPPER])
        self.robot.resolve(env.scene)
        self.jaw = SceneEntityCfg("robot", joint_names=[GRIPPER])
        self.jaw.resolve(env.scene)
        # The stand grasp's, the tray's for a tile the stand grasp cannot
        # take, and the rack's top grasp's.
        self.held = torch.tensor(
            [
                stand.held_center_in_gripper,
                read_grasp().grasp_point_in_gripper,
                rack.held_center_in_gripper,
            ],
            device=env.device,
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
        k = len(self.held)
        held_center = (
            pos[:, None]
            + quat_apply(
                quat[:, None].expand(-1, k, -1).reshape(-1, 4),
                self.held.expand(len(pos), -1, -1).reshape(-1, 3),
            ).reshape(len(pos), k, 3)
            - origins[:, None]
        )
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
            self.spot,
            self.site,
            seated_steps=self.seated,
            loose_steps=self.loose,
            lifted=self.lifted,
            held_center=held_center,
            gripper=robot.data.joint_pos.torch[:, self.jaw.joint_ids[0]],
            tile_pos=tile_pos - origins[:, None],
            tile_rot=matrix_from_quat(tile_quat),
            start_pos=episode.start_pos - origins,
            laid_corners=episode.laid_corners - origins[:, None, None],
        )
        self.seated, self.loose, self.lifted = (
            verdict.seated_steps,
            verdict.loose_steps,
            verdict.lifted,
        )
        return getattr(verdict, outcome)
