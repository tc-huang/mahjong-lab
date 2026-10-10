"""The tray task for the SO-101, driven by absolute joint position targets,
as the reach task's: a config class per registered task."""

from isaaclab.utils import configclass

from env.mahjong.tasks.reach.config.so101.joint_pos_env_cfg import ActionsCfg
from env.mahjong.tasks.tray.config.so101 import TASKS, cfg_name
from env.mahjong.tasks.tray.tray_env_cfg import TrayEnvCfg


@configclass
class SO101TrayEnvCfg(TrayEnvCfg):
    actions: ActionsCfg = ActionsCfg()


def _with_tiles(n: int, face_set: str | None = None) -> type[SO101TrayEnvCfg]:
    @configclass
    class Cfg(SO101TrayEnvCfg):
        num_tiles: int = n
        faces: str | None = face_set

    Cfg.__name__ = Cfg.__qualname__ = cfg_name(n, face_set)
    return Cfg


globals().update({cfg_name(n, s): _with_tiles(n, s) for n, s in TASKS})
