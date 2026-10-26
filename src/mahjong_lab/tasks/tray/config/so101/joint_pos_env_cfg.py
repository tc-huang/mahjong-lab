"""The tray task for the SO-101, driven by common.env_cfg's absolute joint
position targets: a config class per registered task."""

from isaaclab.utils import configclass

from mahjong_lab.tasks.tray.tray_env_cfg import TrayEnvCfg


@configclass
class Tray7TwosFacesSO101EnvCfg(TrayEnvCfg):
    num_tiles: int = 7
    faces: str | None = "twos"


@configclass
class Tray1RedFacesSO101EnvCfg(TrayEnvCfg):
    num_tiles: int = 1
    faces: str | None = "red"
