"""Registers Mahjong-Reach1-SO101-v1 to Mahjong-Reach17-SO101-v1, and per
set in FACE_SETS a task laying one tile of each of its faces, e.g.
Mahjong-Reach7TwosFaces-SO101-v1."""

from env.mahjong.tasks.common import registry
from env.mahjong.tasks.common.spec import FACE_SETS, MAX_TILES

TASKS: tuple[registry.Variant, ...] = (
    *((n, None) for n in range(1, MAX_TILES + 1)),
    *((len(s), name) for name, s in FACE_SETS.items()),
)
"""(tiles, face set) of each registered task."""


def task_id(num_tiles: int, faces: str | None = None) -> str:
    return registry.task_id("Reach", num_tiles, faces)


def cfg_name(num_tiles: int, faces: str | None = None) -> str:
    """The task's config class in joint_pos_env_cfg."""
    return registry.cfg_name("Reach", num_tiles, faces)


registry.register("Reach", TASKS, __name__)
