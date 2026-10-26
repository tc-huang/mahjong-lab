"""The stand task for the SO-101, driven by common.env_cfg's absolute joint
position targets: a config class per registered task."""

from isaaclab.utils import configclass

from mahjong_lab.tasks.stand.stand_env_cfg import StandEnvCfg


@configclass
class Stand7TwosFacesSO101EnvCfg(StandEnvCfg):
    num_tiles: int = 7
    faces: str | None = "twos"


@configclass
class Stand1RedFacesSO101EnvCfg(StandEnvCfg):
    num_tiles: int = 1
    faces: str | None = "red"
