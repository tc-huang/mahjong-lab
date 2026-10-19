"""The rack tasks for the SO-101, driven by absolute joint position
targets, as the reach task's: a config class per registered task."""

from isaaclab.utils import configclass

from env.mahjong.tasks.rack.config.so101 import STARTS, TASKS, cfg_name
from env.mahjong.tasks.rack.rack_env_cfg import RackEnvCfg
from env.mahjong.tasks.reach.config.so101.joint_pos_env_cfg import ActionsCfg


@configclass
class SO101RackEnvCfg(RackEnvCfg):
    actions: ActionsCfg = ActionsCfg()


def _with_tiles(
    kind: str, n: int, face_set: str | None = None
) -> type[SO101RackEnvCfg]:
    @configclass
    class Cfg(SO101RackEnvCfg):
        num_tiles: int = n
        faces: str | None = face_set
        start_standing: bool = STARTS[kind]

    Cfg.__name__ = Cfg.__qualname__ = cfg_name(kind, n, face_set)
    return Cfg


globals().update({cfg_name(k, n, s): _with_tiles(k, n, s) for k, n, s in TASKS})
