"""Isaac Lab tasks for the SO-101 mahjong light box; importing registers them.

The task ids carry their level, easier to harder; the reach tasks, which test
telling the tiles apart, carry none. Tasks set aside for now are in the
shelved subpackage, which registers them when imported.
"""

import gymnasium as gym

_TASKS = {
    "Mahjong-L3a-TrayRound-SO101-v0": "MahjongTrayRoundEnvCfg",
    "Mahjong-L3b-TrayRect-SO101-v0": "MahjongTrayRectEnvCfg",
    "Mahjong-L4-Stand-SO101-v0": "MahjongStandEnvCfg",
    "Mahjong-L5-RackOne-SO101-v0": "MahjongRackOneEnvCfg",
    "Mahjong-L6-RackTwo-SO101-v0": "MahjongRackTwoEnvCfg",
    "Mahjong-Reach-Single-SO101-v0": "MahjongReachSingleEnvCfg",
    "Mahjong-Reach-Fixed-SO101-v0": "MahjongReachFixedEnvCfg",
    "Mahjong-Reach-Random-SO101-v0": "MahjongReachRandomEnvCfg",
}


def register(tasks: dict[str, str], module: str) -> None:
    """Register task ids by the name of their env config class in module."""
    for task_id, cfg in tasks.items():
        gym.register(
            id=task_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"{module}:{cfg}"},
        )


register(_TASKS, f"{__name__}.env_cfg")
