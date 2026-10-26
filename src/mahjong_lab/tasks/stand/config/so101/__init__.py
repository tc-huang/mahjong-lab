"""Registers Mahjong-Stand7TwosFaces-SO101-v1: the twos set's seven faces,
one tile of each, as the tray task's Mahjong-Tray7TwosFaces-SO101-v1; and
Mahjong-Stand1RedFaces-SO101-v1, the Red Dragon alone, as
Mahjong-Tray1RedFaces-SO101-v1."""

from mahjong_lab.tasks.common import registration

TASKS: tuple[tuple[int, str | None], ...] = ((7, "twos"), (1, "red"))
"""(tiles, face set) of each registered task; joint_pos_env_cfg has a
config class for each."""


def task_id(num_tiles: int, faces: str | None = None) -> str:
    return registration.task_id("Stand", num_tiles, faces)


TASK_IDS: dict[tuple[int, str | None], str] = {t: task_id(*t) for t in TASKS}
"""Each registered task's ID, by (tiles, face set)."""

registration.register("Stand", TASKS, __name__)
