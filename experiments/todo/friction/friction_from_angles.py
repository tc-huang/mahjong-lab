# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = []
# ///
"""Friction coefficients from the tilt test's slip heights, per README_zh_hant.md.

Reads a CSV with one row per trial and these columns:

- pair: what slides on what, e.g. jaw_pla_tile.
- face: the tile face on the surface, side (height by thickness, the one the
  jaws grip) or back (height by width).
- layers: the coupon's layer lines against the slope, along, across or na.
- load_g: the load cap and what is in it, weighed together; 0 without.
- kind: static (slip from rest) or kinetic (keeps sliding after a tap).
- direction: fwd or rev, the rig turned half a turn on the table between them.
- rise_mm, length_mm: how high the board's underside stands at length_mm
  from its pivot edge, both along the board, when the tile slips.

The board's angle to the table is asin(rise_mm / length_mm). The table's own
tilt along the slope adds to it one way and subtracts the other, so each
group's tilt is half the difference of its rev and fwd means, and every
trial is corrected by it before mu = tan(angle). A group whose mean is
within TIP_MARGIN of the tile's tipping limit is flagged: there the tile may
have tipped rather than slid.

Usage:
    uv run experiments/todo/friction/friction_from_angles.py trials.csv
"""

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_friction_props import (
    TILE_HEIGHT,
    TILE_THICKNESS,
    TIP_TAN_UNLOADED,
    tip_tan,
)

TIP_MARGIN = 0.9


def tip_limit(face, load_g):
    if face == "side":
        return tip_tan(load_g) if load_g else TIP_TAN_UNLOADED
    if face == "back":
        if load_g:
            raise SystemExit("The load cap fits the side face only.")
        return (TILE_HEIGHT / 2) / (TILE_THICKNESS / 2)
    raise SystemExit(f"face must be side or back, not {face!r}")


def main():
    parser = argparse.ArgumentParser(
        description="Friction coefficients from the tilt test's slip heights."
    )
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()

    groups = defaultdict(lambda: {"fwd": [], "rev": []})
    with args.csv.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (
                row["pair"],
                row["face"],
                row["layers"],
                float(row["load_g"]),
                row["kind"],
            )
            if row["direction"] not in ("fwd", "rev"):
                raise SystemExit(f"direction must be fwd or rev: {row}")
            angle = math.degrees(
                math.asin(float(row["rise_mm"]) / float(row["length_mm"]))
            )
            groups[key][row["direction"]].append(angle)

    print(
        "pair, face, layers, load_g, kind: n fwd+rev, table tilt deg, "
        "angle deg, mu mean, sd, se"
    )
    for (pair, face, layers, load_g, kind), runs in sorted(groups.items()):
        line = f"{pair}, {face}, {layers}, {load_g:g}, {kind}: "
        if not runs["fwd"] or not runs["rev"]:
            print(line + "needs trials in both directions; skipped")
            continue
        tilt = (statistics.fmean(runs["rev"]) - statistics.fmean(runs["fwd"])) / 2
        angles = [a + tilt for a in runs["fwd"]] + [a - tilt for a in runs["rev"]]
        mus = [math.tan(math.radians(a)) for a in angles]
        n = len(mus)
        mean = statistics.fmean(mus)
        sd = statistics.stdev(mus)
        line += (
            f"{len(runs['fwd'])}+{len(runs['rev'])}, {tilt:+.2f}, "
            f"{statistics.fmean(angles):.2f}, {mean:.3f}, {sd:.3f}, "
            f"{sd / math.sqrt(n):.3f}"
        )
        limit = tip_limit(face, load_g)
        if mean > TIP_MARGIN * limit:
            line += f"  <- near tipping at mu {limit:.2f}; check it slid"
        print(line)


if __name__ == "__main__":
    main()
