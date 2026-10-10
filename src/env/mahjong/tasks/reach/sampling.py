"""How a reach episode lays its tiles out.

The target comes first: its face, uniform over spec.faces (the set's 42
unless the spec names fewer), then its pose, so that a seed lays the
target out alike whatever the number of tiles. The decoys' faces are drawn
without replacement from the tiles spawned of every other face of those,
at most copies_per_face of each and never more than a full set has. Every
tile lies face up, uniform in position over the pad and in yaw, with its
four corners on the pad and within the radius the jaw's tip reaches; a
decoy also stays min_gap_m clear of the tiles already laid.

A task may keep room around the target (Clearance): the target then lies
within a radius of its own, the rectangle around it stays clear of fixed
outlines such as the tray's, and the decoys stay out of the rectangle too.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from shapely.geometry import Polygon

from env.mahjong.faces import faces
from env.mahjong.layout import Layout, Reach
from env.mahjong.tasks.reach.spec import MAX_TILES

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
    """Room a task keeps around the target."""

    radius: float
    """The target's corners lie within this distance of the pan axis [m]."""
    half_size: tuple[float, float]
    """Of the rectangle, centered on the target and along its own x and y,
    that the decoys and fixed outlines stay out of [m]."""
    fixed: tuple[Polygon, ...] = ()
    """Outlines, in the scene's frame, the rectangle stays clear of."""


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
        max_draws: int = MAX_DRAWS,
        max_restarts: int = MAX_RESTARTS,
        clearance: Clearance | None = None,
    ):
        assert 1 <= spec.num_tiles <= MAX_TILES, spec.num_tiles
        self.spec = spec
        self.layout = layout
        self.max_draws = max_draws
        self.max_restarts = max_restarts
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
        target = self._pose(rng, [], self.clearance)
        assert target is not None, "no pose on the pad within reach"
        kept = [] if self.clearance is None else [self._kept(target)]
        pool = [
            f for f in self.faces if f != target_face for _ in range(self.copies[f])
        ]
        decoy_faces = rng.choice(pool, size=self.spec.num_tiles - 1, replace=False)
        for _ in range(self.max_restarts + 1):
            laid = [target]
            for _ in decoy_faces:
                pose = self._pose(rng, [polygon for _, _, polygon in laid] + kept)
                if pose is None:
                    break
                laid.append(pose)
            else:
                return Episode(
                    tuple(
                        Tile(face, (float(xy[0]), float(xy[1])), float(yaw))
                        for face, (xy, yaw, _) in zip([target_face, *decoy_faces], laid)
                    )
                )
        raise RuntimeError(f"could not lay {self.spec.num_tiles} tiles out")

    def _kept(self, pose) -> Polygon:
        """The rectangle kept clear around the target at pose."""
        assert self.clearance is not None
        xy, yaw, _ = pose
        return Polygon(rectangle(np.array(self.clearance.half_size), xy, yaw))

    def _pose(
        self,
        rng: np.random.Generator,
        laid: list[Polygon],
        clearance: Clearance | None = None,
    ):
        """A pose on the pad within reach and clear of laid, or None after
        max_draws tries; given a clearance, within its radius and with its
        rectangle clear of its fixed outlines."""
        radius = self.radius if clearance is None else clearance.radius
        for _ in range(self.max_draws):
            xy = rng.uniform(*self.pad)
            yaw = rng.uniform(-np.pi, np.pi)
            points = corners(self.layout, xy, yaw)
            if (points < self.pad[0]).any() or (points > self.pad[1]).any():
                continue
            if (np.hypot(*(points - self.pan).T) > radius).any():
                continue
            if clearance is not None:
                kept = Polygon(rectangle(np.array(clearance.half_size), xy, yaw))
                if any(
                    kept.relate_pattern(other, "2********") for other in clearance.fixed
                ):
                    continue
            polygon = Polygon(points)
            grown = polygon.buffer(self.spec.min_gap_m, join_style="mitre")
            if any(grown.relate_pattern(other, "2********") for other in laid):
                continue
            return xy, yaw, polygon
        return None
