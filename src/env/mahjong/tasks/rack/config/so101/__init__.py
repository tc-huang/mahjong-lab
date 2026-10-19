"""Registers the rack tasks: Mahjong-StandRack7TwosFaces-SO101-v1 and
Mahjong-Rack7TwosFaces-SO101-v1, the twos set's seven faces, one tile of
each, as the stand task's Mahjong-Stand7TwosFaces-SO101-v1; and
Mahjong-StandRack1RedFaces-SO101-v1 and Mahjong-Rack1RedFaces-SO101-v1, the
Red Dragon alone, as the tray task's Mahjong-Tray1RedFaces-SO101-v1."""

import gymnasium as gym

STARTS = {"StandRack": False, "Rack": True}
"""Each kind of task, and whether its episodes start with the target
standing at the stand spot."""
TASKS = tuple(
    (kind, n, faces) for kind in STARTS for n, faces in ((7, "twos"), (1, "red"))
)
"""(kind, tiles, face set) of each registered task."""


def task_id(kind: str, num_tiles: int, faces: str | None = None) -> str:
    named = "" if faces is None else f"{faces.capitalize()}Faces"
    return f"Mahjong-{kind}{num_tiles}{named}-SO101-v1"


def cfg_name(kind: str, num_tiles: int, faces: str | None = None) -> str:
    """The task's config class in joint_pos_env_cfg."""
    named = "" if faces is None else f"{faces.capitalize()}Faces"
    return f"{kind}{num_tiles}{named}SO101EnvCfg"


for _kind, _n, _faces in TASKS:
    gym.register(
        id=task_id(_kind, _n, _faces),
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:"
            f"{cfg_name(_kind, _n, _faces)}",
        },
    )
