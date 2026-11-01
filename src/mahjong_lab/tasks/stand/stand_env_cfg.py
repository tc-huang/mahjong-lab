# Copyright 2026 HUANG TZU-CHUN
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The stand task in Isaac Lab: common.env_cfg's, with neither the tray nor
a rack, how an episode is laid out and how it ends. config/<arm>/ adds the
actions and the number of tiles."""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from mahjong_lab.tasks.common.env_cfg import TaskEnvCfg
from mahjong_lab.tasks.stand import mdp
from mahjong_lab.tasks.stand.spec import stand_spec


@configclass
class EventCfg:
    # The arm to its default pose; the tiles, a collection, are lay_out's.
    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    lay_out = EventTerm(func=mdp.lay_out, mode="reset")
    offset_start = EventTerm(func=mdp.offset_start, mode="reset")
    step_physics_once = EventTerm(func=mdp.step_physics_once, mode="startup")


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=mdp.stand_outcome, params={"outcome": "success"})
    pushed = DoneTerm(func=mdp.stand_outcome, params={"outcome": "pushed"})
    dropped = DoneTerm(func=mdp.stand_outcome, params={"outcome": "dropped"})


@configclass
class StandEnvCfg(TaskEnvCfg):
    target_radius_m: float | None = None
    """How far from the pan axis the target may lie, in place of
    StandSpec's; None keeps the spec's."""
    grasp_spread_m: float = 0.0
    """StandSpec's, for a varying policy's grasps (runtime.task_cfg's
    vary)."""
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.apply_spec(stand_spec(self.num_tiles, self.faces))
