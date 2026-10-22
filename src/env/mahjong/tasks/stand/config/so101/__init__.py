"""Registers Mahjong-Stand7TwosFaces-SO101-v1: the twos set's seven faces,
one tile of each, as the tray task's Mahjong-Tray7TwosFaces-SO101-v1."""

from env.mahjong.tasks.common import registry

TASKS: tuple[registry.Variant, ...] = ((7, "twos"),)
"""(tiles, face set) of each registered task."""


def task_id(num_tiles: int, faces: str | None = None) -> str:
    return registry.task_id("Stand", num_tiles, faces)


def cfg_name(num_tiles: int, faces: str | None = None) -> str:
    """The task's config class in joint_pos_env_cfg."""
    return registry.cfg_name("Stand", num_tiles, faces)


registry.register("Stand", TASKS, __name__)
