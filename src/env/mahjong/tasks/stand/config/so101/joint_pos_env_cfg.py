"""The stand task for the SO-101, driven by absolute joint position
targets, as the reach task's: a config class per registered task."""

from isaaclab.utils import configclass

from env.mahjong.tasks.reach.config.so101.joint_pos_env_cfg import ActionsCfg
from env.mahjong.tasks.stand.config.so101 import TASKS, cfg_name
from env.mahjong.tasks.stand.stand_env_cfg import StandEnvCfg


@configclass
class SO101StandEnvCfg(StandEnvCfg):
    actions: ActionsCfg = ActionsCfg()


def _with_tiles(n: int, face_set: str | None = None) -> type[SO101StandEnvCfg]:
    @configclass
    class Cfg(SO101StandEnvCfg):
        num_tiles: int = n
        faces: str | None = face_set

    Cfg.__name__ = Cfg.__qualname__ = cfg_name(n, face_set)
    return Cfg


globals().update({cfg_name(n, s): _with_tiles(n, s) for n, s in TASKS})
