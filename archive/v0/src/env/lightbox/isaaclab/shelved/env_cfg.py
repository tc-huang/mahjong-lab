"""Environments of the shelved mahjong tasks, on the parent package's scene."""

from isaaclab.utils import configclass

from env.lightbox.isaaclab.env_cfg import MahjongEnvCfg


@configclass
class MahjongPickEnvCfg(MahjongEnvCfg):
    """Of five tiles on the pad, set only the 2 of characters in the rack."""

    task: str = "pick"
    episode_length_s: float = 60.0


@configclass
class MahjongSequenceEnvCfg(MahjongEnvCfg):
    """Set the 1, 2 and 3 of characters in the rack, in that order."""

    task: str = "sequence"
    episode_length_s: float = 130.0
