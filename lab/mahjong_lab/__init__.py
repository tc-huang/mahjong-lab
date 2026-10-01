"""Isaac Lab tasks for the SO-101 mahjong light box; importing registers them."""

import gymnasium as gym

_TASKS = {
    "Mahjong-Rack-SO101-v0": "MahjongRackEnvCfg",
    "Mahjong-Pick-SO101-v0": "MahjongPickEnvCfg",
    "Mahjong-Sequence-SO101-v0": "MahjongSequenceEnvCfg",
}

for _task_id, _cfg in _TASKS.items():
    gym.register(
        id=_task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:{_cfg}"},
    )
