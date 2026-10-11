"""What a tray task asks, and how it is judged: pick the named tile up off
the pad and put it in the tray's pocket.

Where each default comes from: src/env/mahjong/README_zh_hant.md, "Tray".
"""

from dataclasses import dataclass

from env.mahjong.tasks.reach.spec import CONTROL_HZ, FACE_SETS


@dataclass(frozen=True)
class TraySpec:
    num_tiles: int
    """Tiles on the pad, the target among them."""
    copies_per_face: int = 2
    """Tiles spawned per face, at most a full set's count of it."""
    min_gap_m: float = 0.0
    """Least distance between two tiles on the pad; they may touch."""
    target_radius_m: float = 0.2298
    """The most the target's corners lie from the pan axis, short of where
    the arm grasps (grasp.json): the radius the PhysX acceptance laid targets
    within, 128 of 128 episodes succeeding, 2026-10-11. grasp.json then held
    a 20 mm grid's measure; the 5 mm grid's reaches farther, not yet tried
    on PhysX."""
    keep_out_margin_m: float = 0.005
    """Added on every side to the rectangle the arm's colliders fill around
    a tile as it is grasped, which other tiles and the tray stay out of."""
    room_around_every_tile: bool = True
    """Whether every tile keeps that room, as the owner chose: kept around
    the target alone, the empty room around it would tell it apart."""
    max_corner_shift_m: float = 0.001
    """How far a corner of another tile's face may move from where it was
    laid; the target moves as it is picked."""
    lift_m: float = 0.010
    """How far above where it was laid the target's center has to rise for
    it to have been picked up: past any jostle on the pad, short of a tile's
    thickness, so one dropped onto another tile counts as dropped."""
    in_hand_m: float = 0.011
    """How near the grasp point the target's center has to be for it to be
    in the hand: half the tile's width, beyond which the jaws no longer
    hold it across."""
    dwell_s: float = 1.0
    """How long the target has to sit in the pocket, out of the hand, to
    succeed, and to be out of the hand off the pocket to have dropped."""
    episode_length_s: float = 20.0
    """v0's TrayRect's; to revisit once the scripted demonstrations' times
    are known."""
    faces: tuple[str, ...] | None = None
    """The faces laid out, the target's and the decoys'; None is all 42."""

    @property
    def dwell_steps(self) -> int:
        return round(self.dwell_s * CONTROL_HZ)


def tray_spec(num_tiles: int, faces: str | None = None) -> TraySpec:
    """The spec of a task with num_tiles tiles, laying out all 42 faces, or
    one tile of each face in FACE_SETS[faces]."""
    if faces is None:
        return TraySpec(num_tiles=num_tiles)
    return TraySpec(num_tiles=num_tiles, copies_per_face=1, faces=FACE_SETS[faces])
