"""The tray task's reset: the reach task's, laying the tiles out with room
kept around the target and naming it in the tray task's words, and the
arm's base moved by Isaac Lab's domain randomization when the env asks."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from isaaclab.envs.mdp import reset_root_state_uniform
from isaaclab.managers import SceneEntityCfg

from env.mahjong.layout import read_grasp, read_reach
from env.mahjong.tasks.reach.mdp import events as reach
from env.mahjong.tasks.reach.sampling import Sampler
from env.mahjong.tasks.tray.instruction import instruction
from env.mahjong.tasks.tray.sampling import sampler
from env.mahjong.tasks.tray.spec import TraySpec, tray_spec

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class lay_out(reach.lay_out):
    def make_spec(self, env: ManagerBasedRLEnv) -> TraySpec:  # type: ignore[override]
        spec = tray_spec(env.cfg.num_tiles, env.cfg.faces)
        if env.cfg.target_radius_m is not None:
            spec = replace(spec, target_radius_m=env.cfg.target_radius_m)
        return replace(spec, grasp_spread_m=env.cfg.grasp_spread_m)

    def make_sampler(self) -> Sampler:
        assert isinstance(self.spec, TraySpec)
        return sampler(self.spec, self.layout, read_reach(), read_grasp())

    def instruction(self, face_id: str) -> str:
        return instruction(face_id)


def move_arm(env: ManagerBasedRLEnv, env_ids) -> None:
    """Moves each resetting environment's arm base off where layout.json
    puts it by Isaac Lab's reset_root_state_uniform, within
    env.cfg.arm_pose_range, the moves the real arm's placement was found
    off by; nothing when that is empty. The pad, its tiles, the tray and
    front_cam stay. Runs after reset_scene_to_default, which puts the base
    back."""
    if not env.cfg.arm_pose_range:
        return
    reset_root_state_uniform(
        env,
        env_ids,
        pose_range=dict(env.cfg.arm_pose_range),
        velocity_range={},
        asset_cfg=SceneEntityCfg("robot"),
    )
