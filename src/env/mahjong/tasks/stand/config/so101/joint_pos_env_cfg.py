"""The stand task for the SO-101, driven by absolute joint position
targets, as every task's: a config class per registered task."""

from isaaclab.utils import configclass

from env.mahjong.tasks.common.so101 import ActionsCfg
from env.mahjong.tasks.stand.stand_env_cfg import StandEnvCfg


@configclass
class SO101StandEnvCfg(StandEnvCfg):
    actions: ActionsCfg = ActionsCfg()


@configclass
class Stand7TwosFacesSO101EnvCfg(SO101StandEnvCfg):
    num_tiles: int = 7
    faces: str | None = "twos"
