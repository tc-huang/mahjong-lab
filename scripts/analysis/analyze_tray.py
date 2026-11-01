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

"""Sort the episodes serve.py --task tray logged by how far the policy got
with the target, and with --faces also by how far out the target lay.

Runs in the repository's uv environment, on serve.py's episodes.jsonl:

    uv run python scripts/analysis/analyze_tray.py \\
        outputs/eval/<run>/episodes.jsonl --faces red

An episode that lifted the tile (by LIFT_MM) is told apart by where it
ended: dropped while still in the air, held off its grasp point, as the
task's in-hand radius judges a tile grasped near one end; dropped near the
pocket, released but not seated; or ending over the pocket without letting
go. One that never lifted it is told apart by whether the grasp point ever
came within REACH_MM of the tile.

--faces names the face set the episodes were laid out with; each episode's
target is sampled again from its seed, as the task did, and its distance
from the pan axis sorted into BANDS: near ones are grasped straight down,
farther ones leaning out.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

LIFT_MM = 10.0
REACH_MM = 15.0
NEAR_POCKET_MM = 20.0
AIRBORNE_MM = 15.0
"""A dropped tile still this high had not fallen."""
BANDS = ((0.24, "<0.24 m"), (0.28, "0.24 to 0.28 m"), (float("inf"), ">=0.28 m"))
"""(upper bound [m], name) of the target's distance from the pan axis."""


def stage(row: dict) -> str:
    """How far an episode got with its target."""
    outcome = row["outcome"]
    if outcome in ("success", "pushed"):
        return outcome
    if (row["max_lift_mm"] or 0) >= LIFT_MM:
        near = row["min_pocket_mm_lifted"]
        over_pocket = near is not None and near <= NEAR_POCKET_MM
        if outcome == "dropped":
            if (row["final_lift_mm"] or 0) > AIRBORNE_MM:
                return "lifted, held off-center, judged dropped in the air"
            if over_pocket:
                return "lifted, released over the pocket, not seated"
            return "lifted, dropped off the pocket"
        if over_pocket:
            return "over the pocket, never let go or seated"
        return "lifted, never brought over the pocket"
    if row["min_grasp_mm"] is not None and row["min_grasp_mm"] <= REACH_MM:
        return f"reached within {REACH_MM:.0f} mm, never lifted it"
    return f"never within {REACH_MM:.0f} mm of the tile"


def band(distance: float) -> str:
    return next(name for bound, name in BANDS if distance < bound)


def median(rows: list[dict], key: str) -> float | None:
    values = [r[key] for r in rows if r[key] is not None]
    return round(float(np.median(values)), 1) if values else None


def target_distances(rows: list[dict], faces: str) -> list[float]:
    """Each episode's target's distance from the pan axis [m], sampled
    again from the episode's seed."""
    from mahjong_lab.layout import read_grasp, read_layout, read_reach
    from mahjong_lab.tasks.common.sampling import episode_rng
    from mahjong_lab.tasks.tray.config.so101 import TASKS
    from mahjong_lab.tasks.tray.sampling import sampler
    from mahjong_lab.tasks.tray.spec import tray_spec

    (num_tiles,) = [n for n, f in TASKS if f == faces]
    layout = read_layout()
    sample = sampler(
        tray_spec(num_tiles, faces), layout, read_reach(), read_grasp()
    ).sample
    pan = np.array(layout.pan_axis_xy)
    return [
        float(np.hypot(*(np.array(sample(episode_rng(*r["episode"])).target.xy) - pan)))
        for r in rows
    ]


def report(path: Path, faces: str | None) -> None:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    outcomes = dict(Counter(r["outcome"] for r in rows))
    print(f"== {path}: {len(rows)} episodes, outcomes {outcomes}")
    for name, count in Counter(stage(r) for r in rows).most_common():
        print(f"  {count:3d}  {name}")
    print(
        "  median min_grasp_mm",
        median(rows, "min_grasp_mm"),
        "max_lift_mm",
        median(rows, "max_lift_mm"),
        "in_hand_steps",
        median(rows, "in_hand_steps"),
    )
    if faces:
        bands: dict[str, Counter] = defaultdict(Counter)
        for r, d in zip(rows, target_distances(rows, faces), strict=True):
            bands[band(d)][stage(r)] += 1
        for _, name in BANDS:
            if name in bands:
                stages = bands[name]
                print(
                    f"  {name}: {stages.total()} episodes, "
                    + ", ".join(f"{k} {v}" for k, v in stages.most_common())
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sort tray episodes by how far they got."
    )
    parser.add_argument("episodes", type=Path, nargs="+", help="episodes.jsonl files")
    parser.add_argument("--faces", help="the face set, to sort by target distance")
    args = parser.parse_args()
    for path in args.episodes:
        report(path, args.faces)


if __name__ == "__main__":
    main()
