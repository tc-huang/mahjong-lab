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

# /// script
# requires-python = ">=3.13"
# dependencies = ["av==15.1.0", "pillow"]
# ///
"""Compare VLABench evaluation runs of archive/cloud/skypilot/vlabench_eval.yaml.

Prints, for each track and task the runs share, each run's successes,
episodes kept, mean intention score, episodes with progress of at least 0.5,
and mean steps, from the runs' <track>/<task>/detail_info.json.

--sheet TRACK EPISODE also writes a PNG of that episode's video from each
run, one run per row, at --frames steps: the videos are kept in outputs/,
not in experiments/.

Usage:
    uv run scripts/vlabench/compare_runs.py \\
        experiments/vlabench/results/pi05-primitive-10task_20261009_050502 \\
        experiments/vlabench/results/pi05_vlabench_mahjong_20261009_110847
    uv run scripts/vlabench/compare_runs.py \\
        outputs/vlabench/pi05-primitive-10task_20261009_050502 \\
        outputs/vlabench/pi05_vlabench_mahjong_20261009_110847 \\
        --sheet track_1_in_distribution 0 --out episode0.png
"""

import argparse
import json
from pathlib import Path

import av
from PIL import Image

TILE = 300


def cells(run: Path) -> dict[tuple[str, str], list[dict]]:
    return {
        (f.parent.parent.name, f.parent.name): json.loads(f.read_text())
        for f in sorted(run.glob("*/*/detail_info.json"))
    }


def table(runs: list[Path]) -> None:
    found = [cells(run) for run in runs]
    shared = sorted(set.intersection(*(set(f) for f in found)))
    print(
        "| Track | Task | Run | Successes / kept | Intention | Progress >= 0.5 | Mean steps |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for track, task in shared:
        for run, infos in zip(runs, found):
            rows = infos[(track, task)]
            n = len(rows)
            print(
                f"| {track} | {task} | {run.name} | {sum(r['success'] for r in rows)} / {n} |"
                f" {sum(r['intention_score'] for r in rows) / n:.2f} |"
                f" {sum(r['progress_score'] >= 0.5 for r in rows)} |"
                f" {sum(r['consumed_step'] for r in rows) / n:.0f} |"
            )


def sheet(
    runs: list[Path], track: str, episode: int, steps: list[int], out: Path
) -> None:
    canvas = Image.new("RGB", (TILE * len(steps), TILE * len(runs)))
    for row, run in enumerate(runs):
        videos = list(run.glob(f"{track}/*/videos/{episode}_success_*.mp4"))
        if len(videos) != 1:
            raise SystemExit(
                f"{run}: expected one video of episode {episode}, found {videos}"
            )
        with av.open(str(videos[0])) as container:
            frames = [f.to_image() for f in container.decode(video=0)]
        print(f"{run.name}: {videos[0].name}, {len(frames)} steps")
        for col, step in enumerate(steps):
            frame = frames[min(step, len(frames) - 1)].resize((TILE, TILE))
            canvas.paste(frame, (col * TILE, row * TILE))
    canvas.save(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+", help="run directories")
    parser.add_argument("--sheet", nargs=2, metavar=("TRACK", "EPISODE"))
    parser.add_argument(
        "--frames", type=int, nargs="+", default=[0, 15, 30, 45, 60, 80, 110, 150]
    )
    parser.add_argument("--out", type=Path, default=Path("episode.png"))
    args = parser.parse_args()
    if args.sheet:
        track, episode = args.sheet
        sheet(args.runs, track, int(episode), args.frames, args.out)
    else:
        table(args.runs)


if __name__ == "__main__":
    main()
