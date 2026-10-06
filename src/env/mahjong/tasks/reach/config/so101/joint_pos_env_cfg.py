"""The reach task for the SO-101, driven by absolute joint position targets,
one config class per number of tiles: Reach1SO101EnvCfg to
Reach17SO101EnvCfg."""

from isaaclab.envs import mdp
from isaaclab.utils import configclass

from env.mahjong.assets import SO101_JOINTS
from env.mahjong.tasks.reach.reach_env_cfg import ReachEnvCfg
from env.mahjong.tasks.reach.spec import MAX_TILES


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(SO101_JOINTS),
        scale=1.0,
        use_default_offset=False,
        preserve_order=True,
    )


@configclass
class SO101ReachEnvCfg(ReachEnvCfg):
    actions: ActionsCfg = ActionsCfg()


def cfg_name(num_tiles: int) -> str:
    return f"Reach{num_tiles}SO101EnvCfg"


def _with_tiles(n: int) -> type[SO101ReachEnvCfg]:
    @configclass
    class Cfg(SO101ReachEnvCfg):
        num_tiles: int = n

    Cfg.__name__ = Cfg.__qualname__ = cfg_name(n)
    return Cfg


globals().update({cfg_name(n): _with_tiles(n) for n in range(1, MAX_TILES + 1)})
