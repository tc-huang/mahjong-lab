"""Mahjong tasks set aside for now; importing registers them.

They read the tiles' faces to choose which to move, which the tasks in the
parent package do not need yet.
"""

from env.lightbox.isaaclab import register

_TASKS = {
    "Mahjong-L7-Pick-SO101-v0": "MahjongPickEnvCfg",
    "Mahjong-L8-Sequence-SO101-v0": "MahjongSequenceEnvCfg",
}

register(_TASKS, f"{__name__}.env_cfg")
