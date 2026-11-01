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

"""Summarize a v1 reach evaluation's episodes.jsonl (src/mahjong_lab/scripts/serve.py).

Besides how episodes ended, it tells where the time-outs ended and, with the
per-tile fields serve.py writes, whether the policy went for the target:

- a time-out ended "over target" when the tip ended within 11 mm of the
  target face's center (the face is 22 x 29 mm) and -1 to 10 mm above it,
  the task's height band; "over another tile" when it ended that close above
  another one; else "away";
- the tile the policy went for, against the target, which chance picks one
  time in the number of tiles;
- a relaxed success: over the target's face for 30 steps in a row, still or
  not, and no tile pushed.

serve.py has logged the tile the policy went for in two ways. Files from the
robomimic runs (experiments/mahjong/v1_robomimic_reach07_v0_zh_hant.md) have
per-tile fields: the tile the tip came closest to, and the one it spent the
most steps over in the height band. Later files have pointing fields: the
tile the tip pointed at the most steps, and the first it settled on, within
20 mm of a face's center and -5 to 50 mm above it. Either is summarized.

    uv run python scripts/analysis/reach_eval_summary.py outputs/eval/<run>/episodes.jsonl
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

HOLD_RAD_S = 0.046
DWELL_STEPS = 30


def where(ep: dict) -> str:
    in_band = -1 <= ep["final_height_mm"] <= 10
    if in_band and ep["final_target_mm"] <= 11:
        return "over target"
    if in_band and not ep["nearest_is_target"] and ep["nearest_mm"] <= 11:
        return "over another tile"
    return "away"


def median(values: list[float]) -> str:
    return f"{statistics.median(values):.1f}" if values else "-"


def pointing(episodes: list[dict]) -> list[str]:
    """Whether the policy went for the target, from serve.py's pointing
    fields."""
    n = len(episodes)
    pointed = [ep for ep in episodes if ep["most_pointed_face"] is not None]
    most = sum(ep["most_pointed_face"] == ep["target"] for ep in pointed)
    settled = [ep for ep in episodes if ep["first_settled_face"] is not None]
    first = sum(ep["first_settled_face"] == ep["target"] for ep in settled)
    ever = sum(ep["target"] in ep["pointed_steps"] for ep in episodes)
    over_target = sum(ep["longest_over_steps"] > 0 for ep in episodes)
    relaxed = sum(
        ep["longest_over_steps"] >= DWELL_STEPS and ep["outcome"] != "pushed"
        for ep in episodes
    )
    # Files before serve.py logged the pad's faces leave chance out.
    chance = (
        f"chance {1 / len(episodes[0]['faces']):.0%}"
        if "faces" in episodes[0]
        else "chance unknown"
    )
    return [
        f"target identification ({chance}):",
        f"  tile pointed at the most steps is the target: {most}/{len(pointed)}",
        f"  first tile settled on is the target: {first}/{len(settled)}",
        f"  tip ever pointed at the target: {ever}/{n}",
        f"  tip ever over the target's face in the band: {over_target}/{n}",
        f"  relaxed success: {relaxed}/{n}",
    ]


def summarize(path: Path) -> None:
    episodes = [json.loads(line) for line in path.open()]
    n = len(episodes)
    print(f"== {path}: {n} episodes")
    print("outcomes:", dict(Counter(ep["outcome"] for ep in episodes)))
    timeouts = [ep for ep in episodes if ep["outcome"] == "time_out"]
    print("time-outs by where they ended:", dict(Counter(map(where, timeouts))))
    for name in ("over target", "over another tile", "away"):
        group = [ep for ep in timeouts if where(ep) == name]
        if not group:
            continue
        speeds = [ep["max_speed_last_s"] for ep in group]
        still = sum(s <= HOLD_RAD_S for s in speeds)
        print(
            f"  {name}: {len(group)}; last second's top speed median"
            f" {median(speeds)} rad/s ({still} still),"
            f" to target {median([ep['final_target_mm'] for ep in group])} mm,"
            f" height {median([ep['final_height_mm'] for ep in group])} mm"
        )
    closest = [ep["min_target_mm"] for ep in episodes]
    print(
        f"closest the tip came to the target: median {median(closest)} mm,"
        f" {sum(c <= 11 for c in closest)} episodes within 11 mm"
    )
    if "closest_face" in episodes[0]:
        tiles = len(episodes[0]["faces"])
        hits = sum(ep["closest_face"] == ep["target"] for ep in episodes)
        dwelt = [ep for ep in episodes if max(ep["over_steps"]) > 0]
        longest = sum(
            ep["over_steps"].index(max(ep["over_steps"])) == 0 for ep in dwelt
        )
        relaxed = sum(
            ep["over_run_max"][0] >= DWELL_STEPS and ep["outcome"] != "pushed"
            for ep in episodes
        )
        over_target = sum(ep["over_steps"][0] > 0 for ep in episodes)
        print(f"target identification (chance {1 / tiles:.0%}):")
        print(f"  closest tile is the target: {hits}/{n} ({hits / n:.0%})")
        print(f"  tile the tip was over longest is the target: {longest}/{len(dwelt)}")
        print(f"  tip ever over the target's face in the band: {over_target}/{n}")
        print(f"  relaxed success: {relaxed}/{n}")
    elif "pointed_steps" in episodes[0]:
        for line in pointing(episodes):
            print(line)
    for face in sorted({ep["target"] for ep in episodes}):
        ends = Counter(
            where(ep) if ep["outcome"] == "time_out" else ep["outcome"]
            for ep in episodes
            if ep["target"] == face
        )
        print(f"  {face}: {dict(ends)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a reach evaluation.")
    parser.add_argument("episodes", type=Path, nargs="+")
    for path in parser.parse_args().episodes:
        summarize(path)


if __name__ == "__main__":
    main()
