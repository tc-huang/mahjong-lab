"""Registers Mahjong-Reach1-SO101-v1 to Mahjong-Reach17-SO101-v1."""

import gymnasium as gym

from env.mahjong.tasks.reach.spec import MAX_TILES


def task_id(num_tiles: int) -> str:
    return f"Mahjong-Reach{num_tiles}-SO101-v1"


for _n in range(1, MAX_TILES + 1):
    gym.register(
        id=task_id(_n),
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:Reach{_n}SO101EnvCfg",
        },
    )
