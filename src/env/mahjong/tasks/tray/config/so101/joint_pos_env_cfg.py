"""The tray task for the SO-101, driven by absolute joint position targets,
as every task's: a config class per registered task."""

from isaaclab.utils import configclass

from env.mahjong.tasks.common.so101 import ActionsCfg, with_tiles
from env.mahjong.tasks.tray.config.so101 import TASKS, cfg_name
from env.mahjong.tasks.tray.tray_env_cfg import TrayEnvCfg


@configclass
class SO101TrayEnvCfg(TrayEnvCfg):
    actions: ActionsCfg = ActionsCfg()


globals().update(
    {
        cfg_name(n, s): with_tiles(SO101TrayEnvCfg, cfg_name(n, s), n, s)
        for n, s in TASKS
    }
)
