"""What every mahjong task gives the SO-101: absolute joint position targets
for its six joints, unscaled and with no default offset."""

from isaaclab.envs import mdp
from isaaclab.utils import configclass

from env.mahjong.assets import SO101_JOINTS


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(SO101_JOINTS),
        scale=1.0,
        use_default_offset=False,
        preserve_order=True,
    )
