"""Registers Mahjong-Tray7TwosFaces-SO101-v1: the twos set's seven faces,
one tile of each, as the reach task's Mahjong-Reach7TwosFaces-SO101-v1; and
Mahjong-Tray1RedFaces-SO101-v1, the Red Dragon alone."""

from env.mahjong.tasks.common import registry

TASKS: tuple[registry.Variant, ...] = ((7, "twos"), (1, "red"))
"""(tiles, face set) of each registered task."""


def task_id(num_tiles: int, faces: str | None = None) -> str:
    return registry.task_id("Tray", num_tiles, faces)


def cfg_name(num_tiles: int, faces: str | None = None) -> str:
    """The task's config class in joint_pos_env_cfg."""
    return registry.cfg_name("Tray", num_tiles, faces)


registry.register("Tray", TASKS, __name__)
