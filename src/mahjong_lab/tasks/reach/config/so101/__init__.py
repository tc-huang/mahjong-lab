"""Registers Mahjong-Reach1-SO101-v1 to Mahjong-Reach17-SO101-v1, and per
set in FACE_SETS a task laying one tile of each of its faces, e.g.
Mahjong-Reach7TwosFaces-SO101-v1."""

import gymnasium as gym

from mahjong_lab.tasks.common.spec import FACE_SETS, MAX_TILES

TASKS: tuple[tuple[int, str | None], ...] = (
    *((n, None) for n in range(1, MAX_TILES + 1)),
    *((len(s), name) for name, s in FACE_SETS.items()),
)
"""(tiles, face set) of each registered task, the face set None for all 42
faces."""


def _name(num_tiles: int, faces: str | None) -> str:
    named = "" if faces is None else f"{faces.capitalize()}Faces"
    return f"Reach{num_tiles}{named}"


def task_id(num_tiles: int, faces: str | None = None) -> str:
    """E.g. Mahjong-Reach7TwosFaces-SO101-v1."""
    return f"Mahjong-{_name(num_tiles, faces)}-SO101-v1"


def cfg_name(num_tiles: int, faces: str | None = None) -> str:
    """The task's config class in joint_pos_env_cfg, e.g.
    Reach7TwosFacesSO101EnvCfg."""
    return f"{_name(num_tiles, faces)}SO101EnvCfg"


for _num_tiles, _faces in TASKS:
    gym.register(
        id=task_id(_num_tiles, _faces),
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:"
            f"{cfg_name(_num_tiles, _faces)}",
        },
    )
