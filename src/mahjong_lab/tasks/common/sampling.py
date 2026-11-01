# Copyright 2026 HUANG TZU-CHUN
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""How an episode lays its tiles out, as the reach task does; the tray and
stand tasks keep room around the tiles with a Clearance.

The target comes first: its face, uniform over spec.faces (the set's 42
unless the spec names fewer), then its pose, so that a seed lays the
target out alike whatever the number of tiles. The decoys' faces are drawn
without replacement from the tiles spawned of every other face of those,
at most copies_per_face of each and never more than a full set has. Every
tile lies face up, uniform in position over the pad and in yaw, with its
four corners on the pad and within the radius the jaw's tip reaches; a
decoy also stays min_gap_m clear of the tiles already laid.

A task may keep room around the target (Clearance): the target then lies
within a radius of its own, the rectangle around it, sized by its distance
from the pan axis, stays clear of fixed outlines such as the tray's, and
the decoys stay out of the rectangle too; and, kept around every tile, each
decoy's rectangle also stays clear of the fixed outlines and the tiles
already laid, so that no tile stands out by the room around it.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from shapely.geometry import Polygon

from mahjong_lab.faces import faces
from mahjong_lab.layout import GraspReach, Layout, Reach
from mahjong_lab.tasks.common.spec import MAX_TILES

# Guards against looping forever. Laying out 1000 seeds of every number of
# tiles up to 29, at min_gap_m 0, a tile took at most 849 draws, and no
# layout had to start its decoys over.
MAX_DRAWS = 1000
MAX_RESTARTS = 1000


class LayoutSpec(Protocol):
    """What laying tiles out reads of a task's spec."""

    @property
    def num_tiles(self) -> int: ...
    @property
    def copies_per_face(self) -> int: ...
    @property
    def min_gap_m(self) -> float: ...
    @property
    def faces(self) -> tuple[str, ...] | None: ...


@dataclass(frozen=True)
class Clearance:
    """Room a task keeps around the target, or every tile."""

    radius: float
    """The target's corners lie within this distance of the pan axis [m]."""
    rooms: tuple[tuple[float, float, float], ...]
    """The rectangle kept around a tile, centered on it and along its own x
    and y, by its center's distance from the pan axis: each band's far end
    and the half size [m], nearest first; past the last band, the last."""
    fixed: tuple[Polygon, ...] = ()
    """Outlines, in the scene's frame, every rectangle stays clear of."""
    every_tile: bool = False
    """Whether every tile keeps its rectangle, not the target alone."""

    def half_size(self, distance: float) -> np.ndarray:
        for far, half_x, half_y in self.rooms:
            if distance < far:
                return np.array([half_x, half_y])
        return np.array(self.rooms[-1][1:])


@dataclass(frozen=True)
class Tile:
    face_id: str
    xy: tuple[float, float]
    """The tile's center in the scene's frame [m]."""
    yaw: float
    """Its turn about +z from the glyph reading along +y [rad]."""


@dataclass(frozen=True)
class Episode:
    tiles: tuple[Tile, ...]
    """Every tile on the pad; the first is the target."""

    @property
    def target(self) -> Tile:
        return self.tiles[0]


def episode_rng(seed: int, env_index: int, episode_index: int) -> np.random.Generator:
    """The episode's own random stream, numpy's SeedSequence of the three."""
    return np.random.default_rng([seed, env_index, episode_index])


def corners(layout: Layout, xy: np.ndarray, yaw: float) -> np.ndarray:
    """The four corners of a tile's face, (4, 2)."""
    return rectangle(np.array(layout.tile_size[:2]) / 2, xy, yaw)


def rectangle(half: np.ndarray, xy: np.ndarray, yaw: float) -> np.ndarray:
    """The four corners, (4, 2), of a rectangle of half size half, (2,),
    centered on xy and turned by yaw."""
    local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
    c, s = np.cos(yaw), np.sin(yaw)
    return local @ np.array([[c, s], [-s, c]]) + xy


class Sampler:
    def __init__(
        self,
        spec: LayoutSpec,
        layout: Layout,
        reach: Reach,
        clearance: Clearance | None = None,
    ):
        assert 1 <= spec.num_tiles <= MAX_TILES, spec.num_tiles
        self.spec = spec
        self.layout = layout
        center = np.array(layout.pad.center_xy)
        half = np.array(layout.pad.size_xy) / 2
        self.pad = (center - half, center + half)
        self.pan = np.array(layout.pan_axis_xy)
        self.radius = reach.radius_from_pan_axis
        self.clearance = clearance
        self.faces = list(spec.faces or [f.id for f in faces()])
        self.copies = {
            f.id: min(f.count, spec.copies_per_face)
            for f in faces()
            if f.id in self.faces
        }

    def sample(self, rng: np.random.Generator) -> Episode:
        target_face = self.faces[rng.integers(len(self.faces))]
        target = self._pose(rng, [], [], target=True)
        assert target is not None, "no pose on the pad within reach"
        pool = [
            f for f in self.faces if f != target_face for _ in range(self.copies[f])
        ]
        decoy_faces = rng.choice(pool, size=self.spec.num_tiles - 1, replace=False)
        for _ in range(MAX_RESTARTS + 1):
            laid = [target]
            for _ in decoy_faces:
                pose = self._pose(
                    rng,
                    [polygon for _, _, polygon, _ in laid],
                    [room for _, _, _, room in laid if room is not None],
                )
                if pose is None:
                    break
                laid.append(pose)
            else:
                return Episode(
                    tuple(
                        Tile(face, (float(xy[0]), float(xy[1])), float(yaw))
                        for face, (xy, yaw, _, _) in zip(
                            [target_face, *decoy_faces], laid
                        )
                    )
                )
        raise RuntimeError(f"could not lay {self.spec.num_tiles} tiles out")

    def _pose(
        self,
        rng: np.random.Generator,
        tiles: list[Polygon],
        rooms: list[Polygon],
        target: bool = False,
    ):
        """A pose on the pad within reach and clear of tiles and rooms, its
        tile's outline and room, or None after MAX_DRAWS tries. The target,
        given a clearance, lies within its radius, and keeps its room clear
        of the fixed outlines; a decoy does so too where every tile keeps
        room, its room clear of tiles as well."""
        clearance = self.clearance
        radius = clearance.radius if clearance is not None and target else self.radius
        keeps = clearance is not None and (target or clearance.every_tile)
        for _ in range(MAX_DRAWS):
            xy = rng.uniform(*self.pad)
            yaw = rng.uniform(-np.pi, np.pi)
            points = corners(self.layout, xy, yaw)
            if (points < self.pad[0]).any() or (points > self.pad[1]).any():
                continue
            if (np.hypot(*(points - self.pan).T) > radius).any():
                continue
            room = None
            if keeps:
                assert clearance is not None
                half = clearance.half_size(float(np.hypot(*(xy - self.pan))))
                room = Polygon(rectangle(half, xy, yaw))
                if any(
                    room.relate_pattern(other, "2********")
                    for other in [*clearance.fixed, *tiles]
                ):
                    continue
            polygon = Polygon(points)
            grown = polygon.buffer(self.spec.min_gap_m, join_style="mitre")
            if any(grown.relate_pattern(other, "2********") for other in tiles + rooms):
                continue
            return xy, yaw, polygon, room
        return None


def grasp_rooms(
    layout: Layout, grasp: GraspReach, margin_m: float, spread_m: float = 0.0
) -> tuple[tuple[float, float, float], ...]:
    """The room a picking task keeps around a tile, by band of distance from
    the pan axis (Clearance.rooms): the rectangle that holds the arm's
    colliders below the tile's top as it is grasped, and the tile itself as
    the closing jaws slide it along its x, either way, grown by margin_m on
    every side; spread_m further along x, for grasps that leave the tile
    that much farther from the fixed jaw."""
    width, height, _ = layout.tile_size
    return tuple(
        (
            far,
            max(jaws_x + spread_m, width / 2 + grasp.tile_slide + spread_m) + margin_m,
            max(jaws_y, height / 2) + margin_m,
        )
        for far, jaws_x, jaws_y in grasp.keep_out_by_distance
    )


def grasp_radius(grasp: GraspReach, target_radius_m: float | None) -> float:
    """The most a picking task's target's corners lie from the pan axis:
    where the arm grasps, or target_radius_m if nearer."""
    if target_radius_m is None:
        return grasp.radius_from_pan_axis
    return min(grasp.radius_from_pan_axis, target_radius_m)
