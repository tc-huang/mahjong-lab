"""Registers Mahjong-Reach1-SO101-v1 to Mahjong-Reach17-SO101-v1, and per
set in FACE_SETS a task laying one tile of each of its faces, e.g.
Mahjong-Reach7TwosFaces-SO101-v1."""

import gymnasium as gym

from env.mahjong.tasks.common.spec import FACE_SETS, MAX_TILES


def task_id(num_tiles: int, faces: str | None = None) -> str:
    named = "" if faces is None else f"{faces.capitalize()}Faces"
    return f"Mahjong-Reach{num_tiles}{named}-SO101-v1"


def cfg_name(num_tiles: int, faces: str | None = None) -> str:
    """The task's config class in joint_pos_env_cfg."""
    named = "" if faces is None else f"{faces.capitalize()}Faces"
    return f"Reach{num_tiles}{named}SO101EnvCfg"


def _register(num_tiles: int, faces: str | None = None) -> None:
    gym.register(
        id=task_id(num_tiles, faces),
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:"
            f"{cfg_name(num_tiles, faces)}",
        },
    )


for _n in range(1, MAX_TILES + 1):
    _register(_n)
for _faces, _set in FACE_SETS.items():
    _register(len(_set), _faces)
