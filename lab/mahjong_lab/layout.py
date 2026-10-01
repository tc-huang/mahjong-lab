"""The light box layout of the rack tasks, as scripts/build_lightbox.py lays out the scenes.

Isaac Lab spawns the static scene, the arm and the tiles as separate assets
(assets/lightbox/lab/). Where they go, and the task, come from the scene USDs
that the Newton examples load too, so both share one layout. build_lightbox
writes them to lab/layout.json: Isaac Lab builds its configs before Kit
starts, so this module must not import pxr.
"""

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIGHTBOX = ROOT / "assets/lightbox"
LAB_ASSETS = LIGHTBOX / "lab"


@dataclass(frozen=True)
class Pose:
    pos: tuple[float, float, float]
    rot: tuple[float, float, float, float]
    """Quaternion (x, y, z, w), as Isaac Lab 3.0 configs take it."""


@dataclass(frozen=True)
class Layout:
    task: dict
    """The scene's task customLayerData, e.g. tile_sequence."""
    arm: Pose
    tiles: dict[str, Pose]
    """Every tile on the pad by name, in the task's `tiles` order."""
    order: list[str]
    """Names of the tiles to set in the rack, from the arm's left."""
    table_top_z: float


@cache
def _data() -> dict:
    return json.loads((LAB_ASSETS / "layout.json").read_text())


def tile_name(path: str) -> str:
    """The name of a scene's tile prim, as in assets/lightbox/lab/tile_<name>.usda."""
    return _data()["tile_names"][path]


def _pose(data: dict) -> Pose:
    return Pose(tuple(data["pos"]), tuple(data["rot"]))


def read_layout(task: str) -> Layout:
    """The layout of a task of layout.json: rack, pick or sequence."""
    data = _data()[task]
    spec = data["task"]
    return Layout(
        task=spec,
        arm=_pose(data["arm"]),
        tiles={name: _pose(pose) for name, pose in data["tiles"].items()},
        order=[tile_name(path) for path in spec["order"]],
        table_top_z=data["table_top_z_m"],
    )


def cameras() -> dict:
    """The scenes' cameras: resolution, clipping range, and per camera its prim
    under the environment and, for one Isaac Lab spawns, its lens."""
    return _data()["cameras"]
