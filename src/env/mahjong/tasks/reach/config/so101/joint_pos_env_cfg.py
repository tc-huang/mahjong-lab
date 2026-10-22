"""The reach task for the SO-101, driven by absolute joint position targets,
one config class per number of tiles: Reach1SO101EnvCfg to
Reach17SO101EnvCfg, and one per set in FACE_SETS, e.g.
Reach7TwosFacesSO101EnvCfg."""

from isaaclab.envs import mdp
from isaaclab.utils import configclass

from env.mahjong.assets import SO101_JOINTS
from env.mahjong.tasks.reach.config.so101 import cfg_name
from env.mahjong.tasks.reach.reach_env_cfg import ReachEnvCfg
from env.mahjong.tasks.reach.spec import FACE_SETS, MAX_TILES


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


def _with_tiles(n: int, face_set: str | None = None) -> type[SO101ReachEnvCfg]:
    @configclass
    class Cfg(SO101ReachEnvCfg):
        num_tiles: int = n
        faces: str | None = face_set

    Cfg.__name__ = Cfg.__qualname__ = cfg_name(n, face_set)
    return Cfg


globals().update({cfg_name(n): _with_tiles(n) for n in range(1, MAX_TILES + 1)})
globals().update(
    {cfg_name(len(s), name): _with_tiles(len(s), name) for name, s in FACE_SETS.items()}
)
