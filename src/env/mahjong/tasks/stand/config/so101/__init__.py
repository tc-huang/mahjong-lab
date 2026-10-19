"""Registers Mahjong-Stand7TwosFaces-SO101-v1: the twos set's seven faces,
one tile of each, as the tray task's Mahjong-Tray7TwosFaces-SO101-v1; and
Mahjong-Stand1RedFaces-SO101-v1, the Red Dragon alone, as
Mahjong-Tray1RedFaces-SO101-v1."""

import gymnasium as gym

TASKS = ((7, "twos"), (1, "red"))
"""(tiles, face set) of each registered task."""


def task_id(num_tiles: int, faces: str | None = None) -> str:
    named = "" if faces is None else f"{faces.capitalize()}Faces"
    return f"Mahjong-Stand{num_tiles}{named}-SO101-v1"


def cfg_name(num_tiles: int, faces: str | None = None) -> str:
    """The task's config class in joint_pos_env_cfg."""
    named = "" if faces is None else f"{faces.capitalize()}Faces"
    return f"Stand{num_tiles}{named}SO101EnvCfg"


for _n, _faces in TASKS:
    gym.register(
        id=task_id(_n, _faces),
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:"
            f"{cfg_name(_n, _faces)}",
        },
    )
