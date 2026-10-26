"""The stand task's reset: common.mdp's, laying the tiles out with room
kept around them and the stand spot, and naming the target in the stand
task's words."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mahjong_lab.layout import read_grasp, read_reach, read_stand
from mahjong_lab.tasks.common.mdp import events as common
from mahjong_lab.tasks.common.sampling import Sampler
from mahjong_lab.tasks.stand.instruction import instruction
from mahjong_lab.tasks.stand.sampling import sampler
from mahjong_lab.tasks.stand.spec import StandSpec, stand_spec

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class lay_out(common.lay_out):
    def make_spec(self, env: ManagerBasedRLEnv) -> StandSpec:
        spec = stand_spec(env.cfg.num_tiles, env.cfg.faces)
        if env.cfg.target_radius_m is not None:
            spec = replace(spec, target_radius_m=env.cfg.target_radius_m)
        return replace(spec, grasp_spread_m=env.cfg.grasp_spread_m)

    def make_sampler(self) -> Sampler:
        assert isinstance(self.spec, StandSpec)
        return sampler(self.spec, self.layout, read_reach(), read_grasp(), read_stand())

    def instruction(self, face_id: str) -> str:
        return instruction(face_id)
