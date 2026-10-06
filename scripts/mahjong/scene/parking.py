"""Where the tiles not on the pad rest: in rows on the light box's roof.

The roof is opaque and every camera is under it, so none sees them, and the
arm cannot reach them. One slot per tile of the full set lets every face
have all its copies spawned.
"""

SLOTS_PER_SIDE = 12
SPACING = 0.04


def slots(
    center_xy: tuple[float, float], roof_top: float, tile_thickness: float
) -> list[tuple[float, float, float]]:
    """Centers of the parked tiles, face up, row by row along y."""
    offset = (SLOTS_PER_SIDE - 1) / 2
    z = roof_top + tile_thickness / 2
    return [
        (
            center_xy[0] + (i - offset) * SPACING,
            center_xy[1] + (j - offset) * SPACING,
            z,
        )
        for i in range(SLOTS_PER_SIDE)
        for j in range(SLOTS_PER_SIDE)
    ]
