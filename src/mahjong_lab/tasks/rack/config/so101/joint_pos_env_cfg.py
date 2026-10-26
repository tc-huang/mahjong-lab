"""The rack tasks for the SO-101, driven by common.env_cfg's absolute joint
position targets: a config class per registered task."""

from isaaclab.utils import configclass

from mahjong_lab.tasks.rack.rack_env_cfg import RackEnvCfg


@configclass
class StandRack7TwosFacesSO101EnvCfg(RackEnvCfg):
    num_tiles: int = 7
    faces: str | None = "twos"


@configclass
class StandRack1RedFacesSO101EnvCfg(RackEnvCfg):
    num_tiles: int = 1
    faces: str | None = "red"


@configclass
class Rack7TwosFacesSO101EnvCfg(RackEnvCfg):
    num_tiles: int = 7
    faces: str | None = "twos"
    start_standing: bool = True


@configclass
class Rack1RedFacesSO101EnvCfg(RackEnvCfg):
    num_tiles: int = 1
    faces: str | None = "red"
    start_standing: bool = True
