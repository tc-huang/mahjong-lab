"""The stand task's reset: the reach task's, laying the tiles out with room
kept around them and the stand spot, and naming the target in the stand
task's words."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from env.mahjong.layout import read_grasp, read_reach, read_stand
from env.mahjong.tasks.reach.mdp import events as reach
from env.mahjong.tasks.reach.sampling import Sampler
from env.mahjong.tasks.stand.instruction import instruction
from env.mahjong.tasks.stand.sampling import sampler
from env.mahjong.tasks.stand.spec import StandSpec, stand_spec

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class lay_out(reach.lay_out):
    def make_spec(self, env: ManagerBasedRLEnv) -> StandSpec:  # type: ignore[override]
        spec = stand_spec(env.cfg.num_tiles, env.cfg.faces)
        if env.cfg.target_radius_m is not None:
            spec = replace(spec, target_radius_m=env.cfg.target_radius_m)
        return replace(spec, grasp_spread_m=env.cfg.grasp_spread_m)

    def make_sampler(self) -> Sampler:
        assert isinstance(self.spec, StandSpec)
        return sampler(self.spec, self.layout, read_reach(), read_grasp(), read_stand())

    def instruction(self, face_id: str) -> str:
        return instruction(face_id)
