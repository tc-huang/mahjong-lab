"""The mahjong tasks' gymnasium IDs and config class names, one per (tiles,
face set) a task lists, and their registration."""

import gymnasium as gym

Variant = tuple[int, str | None]
"""A task's number of tiles and face set, None for all 42 faces."""


def _name(task: str, num_tiles: int, faces: str | None) -> str:
    named = "" if faces is None else f"{faces.capitalize()}Faces"
    return f"{task}{num_tiles}{named}"


def task_id(task: str, num_tiles: int, faces: str | None = None) -> str:
    """E.g. Mahjong-Tray7TwosFaces-SO101-v1."""
    return f"Mahjong-{_name(task, num_tiles, faces)}-SO101-v1"


def cfg_name(task: str, num_tiles: int, faces: str | None = None) -> str:
    """The config class in the task's joint_pos_env_cfg, e.g.
    Tray7TwosFacesSO101EnvCfg."""
    return f"{_name(task, num_tiles, faces)}SO101EnvCfg"


def register(task: str, variants: tuple[Variant, ...], package: str) -> None:
    """Registers each variant, its config the class cfg_name names in
    package's joint_pos_env_cfg."""
    for num_tiles, faces in variants:
        gym.register(
            id=task_id(task, num_tiles, faces),
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{package}.joint_pos_env_cfg:"
                f"{cfg_name(task, num_tiles, faces)}",
            },
        )
