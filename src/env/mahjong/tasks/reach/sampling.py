"""How a reach episode lays its tiles out.

The target comes first: its face, uniform over spec.faces (the set's 42
unless the spec names fewer), then its pose, so that a seed lays the
target out alike whatever the number of tiles. The decoys' faces are drawn
without replacement from the tiles spawned of every other face of those,
at most copies_per_face of each and never more than a full set has. Every
tile lies face up, uniform in position over the pad and in yaw, with its
four corners on the pad and within the radius the jaw's tip reaches; a
decoy also stays min_gap_m clear of the tiles already laid.
"""

from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon

from env.mahjong.faces import faces
from env.mahjong.layout import Layout, Reach
from env.mahjong.tasks.reach.spec import MAX_TILES, ReachSpec

# Guards against looping forever. Laying out 1000 seeds of every number of
# tiles up to 29, at min_gap_m 0, a tile took at most 849 draws, and no
# layout had to start its decoys over.
MAX_DRAWS = 1000
MAX_RESTARTS = 1000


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
    half = np.array(layout.tile_size[:2]) / 2
    local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
    c, s = np.cos(yaw), np.sin(yaw)
    return local @ np.array([[c, s], [-s, c]]) + xy


class Sampler:
    def __init__(
        self,
        spec: ReachSpec,
        layout: Layout,
        reach: Reach,
        max_draws: int = MAX_DRAWS,
        max_restarts: int = MAX_RESTARTS,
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
        self.faces = list(spec.faces or [f.id for f in faces()])
        self.copies = {
            f.id: min(f.count, spec.copies_per_face)
            for f in faces()
            if f.id in self.faces
        }

    def sample(self, rng: np.random.Generator) -> Episode:
        target_face = self.faces[rng.integers(len(self.faces))]
        target = self._pose(rng, [])
        assert target is not None, "no pose on the pad within reach"
        pool = [
            f for f in self.faces if f != target_face for _ in range(self.copies[f])
        ]
        decoy_faces = rng.choice(pool, size=self.spec.num_tiles - 1, replace=False)
        for _ in range(self.max_restarts + 1):
            laid = [target]
            for _ in decoy_faces:
                pose = self._pose(rng, [polygon for _, _, polygon in laid])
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

    def _pose(self, rng: np.random.Generator, laid: list[Polygon]):
        """A pose on the pad within reach and clear of laid, or None after
        max_draws tries."""
        for _ in range(self.max_draws):
            xy = rng.uniform(*self.pad)
            yaw = rng.uniform(-np.pi, np.pi)
            points = corners(self.layout, xy, yaw)
            if (points < self.pad[0]).any() or (points > self.pad[1]).any():
                continue
            if (np.hypot(*(points - self.pan).T) > self.radius).any():
                continue
            polygon = Polygon(points)
            grown = polygon.buffer(self.spec.min_gap_m, join_style="mitre")
            if any(grown.relate_pattern(other, "2********") for other in laid):
                continue
            return xy, yaw, polygon
        return None
