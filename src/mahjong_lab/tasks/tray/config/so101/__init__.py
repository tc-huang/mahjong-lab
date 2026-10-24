"""Registers Mahjong-Tray7TwosFaces-SO101-v1: the twos set's seven faces,
one tile of each, as the reach task's Mahjong-Reach7TwosFaces-SO101-v1; and
Mahjong-Tray1RedFaces-SO101-v1, the Red Dragon alone."""

import gymnasium as gym

TASK_IDS: dict[tuple[int, str | None], str] = {
    (7, "twos"): "Mahjong-Tray7TwosFaces-SO101-v1",
    (1, "red"): "Mahjong-Tray1RedFaces-SO101-v1",
}
"""Each registered task's ID, by (tiles, face set)."""
TASKS = tuple(TASK_IDS)
"""(tiles, face set) of each registered task."""


def task_id(num_tiles: int, faces: str | None = None) -> str:
    return TASK_IDS[num_tiles, faces]


gym.register(
    id="Mahjong-Tray7TwosFaces-SO101-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:Tray7TwosFacesSO101EnvCfg",
    },
)

gym.register(
    id="Mahjong-Tray1RedFaces-SO101-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:Tray1RedFacesSO101EnvCfg",
    },
)
