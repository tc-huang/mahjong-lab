"""The stand task for the SO-101, driven by absolute joint position
targets, as every task's: a config class per registered task."""

from isaaclab.utils import configclass

from env.mahjong.tasks.common.so101 import ActionsCfg, with_tiles
from env.mahjong.tasks.stand.config.so101 import TASKS, cfg_name
from env.mahjong.tasks.stand.stand_env_cfg import StandEnvCfg


@configclass
class SO101StandEnvCfg(StandEnvCfg):
    actions: ActionsCfg = ActionsCfg()


globals().update(
    {
        cfg_name(n, s): with_tiles(SO101StandEnvCfg, cfg_name(n, s), n, s)
        for n, s in TASKS
    }
)
