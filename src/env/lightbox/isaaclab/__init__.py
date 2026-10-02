"""Isaac Lab tasks for the SO-101 mahjong light box; importing registers them.

Listed easier to harder; the ids carry no level, so they stay put when the
order changes. Tasks set aside for now are in the shelved subpackage, which
registers them when imported.
"""

import gymnasium as gym

_TASKS = {
    "Mahjong-ReachSingle-SO101-v0": "MahjongReachSingleEnvCfg",
    "Mahjong-ReachFixed-SO101-v0": "MahjongReachFixedEnvCfg",
    "Mahjong-ReachRandom-SO101-v0": "MahjongReachRandomEnvCfg",
    "Mahjong-TrayRound-SO101-v0": "MahjongTrayRoundEnvCfg",
    "Mahjong-TrayRect-SO101-v0": "MahjongTrayRectEnvCfg",
    "Mahjong-Stand-SO101-v0": "MahjongStandEnvCfg",
    "Mahjong-RackOne-SO101-v0": "MahjongRackOneEnvCfg",
    "Mahjong-RackTwo-SO101-v0": "MahjongRackTwoEnvCfg",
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
