"""The reach task for the SO-101, driven by absolute joint position targets,
one config class per number of tiles: Reach1SO101EnvCfg to
Reach17SO101EnvCfg, and one per set in FACE_SETS, e.g.
Reach7TwosFacesSO101EnvCfg."""

from isaaclab.utils import configclass

from env.mahjong.tasks.common.so101 import ActionsCfg, with_tiles
from env.mahjong.tasks.reach.config.so101 import TASKS, cfg_name
from env.mahjong.tasks.reach.reach_env_cfg import ReachEnvCfg


@configclass
class SO101ReachEnvCfg(ReachEnvCfg):
    actions: ActionsCfg = ActionsCfg()


globals().update(
    {
        cfg_name(n, s): with_tiles(SO101ReachEnvCfg, cfg_name(n, s), n, s)
        for n, s in TASKS
    }
)
