"""The reach task's reset: common.mdp's, laying the tiles out with no room
kept around them and naming the target in the reach task's words."""

from __future__ import annotations

from typing import TYPE_CHECKING

from env.mahjong.layout import read_reach
from env.mahjong.tasks.common.mdp import events as common
from env.mahjong.tasks.common.sampling import Sampler
from env.mahjong.tasks.reach.instruction import instruction
from env.mahjong.tasks.reach.sampling import sampler
from env.mahjong.tasks.reach.spec import ReachSpec, reach_spec

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class lay_out(common.lay_out):
    def make_spec(self, env: ManagerBasedRLEnv) -> ReachSpec:
        return reach_spec(env.cfg.num_tiles, env.cfg.faces)

    def make_sampler(self) -> Sampler:
        assert isinstance(self.spec, ReachSpec)
        return sampler(self.spec, self.layout, read_reach())

    def instruction(self, face_id: str) -> str:
        return instruction(face_id)
