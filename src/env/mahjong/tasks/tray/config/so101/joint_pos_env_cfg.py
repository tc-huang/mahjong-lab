"""The tray task for the SO-101, driven by absolute joint position targets,
as every task's: a config class per registered task."""

from isaaclab.utils import configclass

from env.mahjong.tasks.common.so101 import ActionsCfg
from env.mahjong.tasks.tray.tray_env_cfg import TrayEnvCfg


@configclass
class SO101TrayEnvCfg(TrayEnvCfg):
    actions: ActionsCfg = ActionsCfg()


@configclass
class Tray7TwosFacesSO101EnvCfg(SO101TrayEnvCfg):
    num_tiles: int = 7
    faces: str | None = "twos"


@configclass
class Tray1RedFacesSO101EnvCfg(SO101TrayEnvCfg):
    num_tiles: int = 1
    faces: str | None = "red"
