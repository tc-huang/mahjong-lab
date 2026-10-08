"""What a reach task asks, and how it is judged.

Where each default comes from: src/env/mahjong/README_zh_hant.md, "參數來源".
"""

import math
from dataclasses import dataclass

ENCODER_COUNTS = 4096
"""Counts per turn of the STS3215's encoder: LeRobot 0.6.1's
MODEL_RESOLUTION["sts3215"]."""
CONTROL_HZ = 30
"""LeRobot's default fps, at which it records and runs policies."""
MAX_TILES = 17
"""A Taiwanese mahjong winning hand: five melds and a pair, also the
dealer's starting hand. Laying tiles out holds up to 29 (sampling.py)."""
FACE_SETS: dict[str, tuple[str, ...]] = {
    "v0": (
        "characters_1",
        "characters_2",
        "characters_3",
        "dots_2",
        "bamboo_2",
        "dragon_red",
        "dragon_green",
    ),
}
"""Named sets of faces a task may lay out instead of all 42. v0: the seven
of v0's ReachRandom (src/env/lightbox), to compare v1 with its results."""


@dataclass(frozen=True)
class ReachSpec:
    num_tiles: int
    """Tiles on the pad, the target among them; 1 to MAX_TILES."""
    copies_per_face: int = 2
    """Tiles spawned per face, at most a full set's count of it."""
    min_gap_m: float = 0.0
    """Least distance between two tiles on the pad; they may touch."""
    height_band_m: tuple[float, float] = (-0.001, 0.010)
    """The tip's height above the target's face, along the tile's +z. The
    lower bound allows the tip resting on the face, as the engines let a
    contact sink a little."""
    max_corner_shift_m: float = 0.001
    """How far a corner of a tile's face may move from where it was laid."""
    max_joint_speed_rad_s: float = 2 * math.pi / ENCODER_COUNTS * CONTROL_HZ
    """A joint, the gripper's too, at most this fast counts as still: one
    encoder count per control step, the least motion the real arm
    registers."""
    dwell_s: float = 1.0
    """How long the tip has to stay over the target, still, to succeed."""
    episode_length_s: float = 30.0
    faces: tuple[str, ...] | None = None
    """The faces laid out, the target's and the decoys'; None is all 42."""

    @property
    def dwell_steps(self) -> int:
        """dwell_s in control steps, counted rather than summed so that
        float error cannot drop the last one."""
        return round(self.dwell_s * CONTROL_HZ)


def reach_spec(num_tiles: int, faces: str | None = None) -> ReachSpec:
    """The spec of a task with num_tiles tiles, laying out all 42 faces, or
    one tile of each face in FACE_SETS[faces]."""
    if faces is None:
        return ReachSpec(num_tiles=num_tiles)
    return ReachSpec(num_tiles=num_tiles, copies_per_face=1, faces=FACE_SETS[faces])
