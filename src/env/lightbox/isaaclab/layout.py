"""The light box layout of the mahjong tasks, as scripts/lightbox/build_lightbox.py lays out the scenes.

Isaac Lab spawns the static scene, the arm, the tiles and the tray as separate
assets (assets/scenes/lightbox/lab/). Where they go, and the task, come from
the scene USDs that the Newton examples load too, so both share one layout.
build_lightbox writes them to lab/layout.json: Isaac Lab builds its configs
before Kit starts, so this module must not import pxr.
"""

import json
from dataclasses import dataclass
from functools import cache

from env.paths import ROOT

LIGHTBOX = ROOT / "assets/scenes/lightbox"
LAB_ASSETS = LIGHTBOX / "lab"


@dataclass(frozen=True)
class Pose:
    pos: tuple[float, float, float]
    rot: tuple[float, float, float, float]
    """Quaternion (x, y, z, w), as Isaac Lab 3.0 configs take it."""


@dataclass(frozen=True)
class Tray:
    variant: str
    pose: Pose
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    """Where a reset may put the tray's origin; it stays square to the box."""


@dataclass(frozen=True)
class Rack:
    pose: Pose
    spec: dict
    """The rack's tile_rack customData: its groove's geometry."""


@dataclass(frozen=True)
class Layout:
    kind: str
    """"tray", "stand", "rack" or "reach": which success check the task
    takes."""
    env: str
    """The static scene's file in LAB_ASSETS."""
    task: dict
    """The task spec: the tray's tile_tray customData for the tray tasks, the
    scene's task customLayerData (e.g. tile_sequence) for the others."""
    arm: Pose
    pan_axis_xy: tuple[float, float]
    tiles: dict[str, Pose]
    """Every tile on the pad by name, in the task's `tiles` order."""
    order: list[str]
    """Names of the tiles the task moves; in a rack task, from the arm's left."""
    targets: list[str]
    """Names of the tiles a reach task may name, as its episodes draw them;
    empty for the other tasks."""
    table_top_z: float
    tray: Tray | None
    rack: Rack | None


@cache
def _data() -> dict:
    return json.loads((LAB_ASSETS / "layout.json").read_text())


def tile_name(path: str) -> str:
    """The name of a scene's tile prim, as in assets/scenes/lightbox/lab/tile_<name>.usda."""
    return _data()["tile_names"][path]


def _pose(data: dict) -> Pose:
    return Pose(tuple(data["pos"]), tuple(data["rot"]))


@cache
def read_layout(task: str) -> Layout:
    """The layout of a task of layout.json, e.g. tray_round or rack."""
    data = _data()[task]
    spec = data["task"]
    tray = data.get("tray")
    rack = data.get("rack")
    tiles = {name: _pose(pose) for name, pose in data["tiles"].items()}
    if tray:
        kind = "tray"
    elif rack:
        kind = "rack"
    elif "targets" in spec:
        kind = "reach"
    else:
        kind = "stand"
    return Layout(
        kind=kind,
        env=data["env"],
        task=spec,
        arm=_pose(data["arm"]),
        pan_axis_xy=tuple(data["pan_axis_xy_m"]),
        tiles=tiles,
        order=[tile_name(path) for path in spec["order"]]
        if "order" in spec
        else list(tiles),
        targets=[tile_name(path) for path in spec.get("targets", [])],
        table_top_z=data["table_top_z_m"],
        tray=Tray(
            variant=tray["variant"],
            pose=_pose(tray),
            x_range=tuple(tray["randomization"]["x_range_m"]),
            y_range=tuple(tray["randomization"]["y_range_m"]),
        )
        if tray
        else None,
        rack=Rack(pose=_pose(rack), spec=rack["spec"]) if rack else None,
    )


def cameras() -> dict:
    """The scenes' cameras: resolution, clipping range, and per camera its prim
    under the environment and, for one Isaac Lab spawns, its lens."""
    return _data()["cameras"]
