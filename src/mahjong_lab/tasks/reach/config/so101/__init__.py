"""Registers Mahjong-Reach1-SO101-v1 to Mahjong-Reach17-SO101-v1, and per
set in FACE_SETS a task laying one tile of each of its faces, e.g.
Mahjong-Reach7TwosFaces-SO101-v1."""

from mahjong_lab.tasks.common import registration
from mahjong_lab.tasks.common.spec import FACE_SETS, MAX_TILES

TASKS: tuple[tuple[int, str | None], ...] = (
    *((n, None) for n in range(1, MAX_TILES + 1)),
    *((len(s), name) for name, s in FACE_SETS.items()),
)
"""(tiles, face set) of each registered task, the face set None for all 42
faces."""


def task_id(num_tiles: int, faces: str | None = None) -> str:
    """E.g. Mahjong-Reach7TwosFaces-SO101-v1."""
    return registration.task_id("Reach", num_tiles, faces)


def cfg_name(num_tiles: int, faces: str | None = None) -> str:
    """The task's config class in joint_pos_env_cfg, e.g.
    Reach7TwosFacesSO101EnvCfg."""
    return registration.cfg_name("Reach", num_tiles, faces)


registration.register("Reach", TASKS, __name__)
