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
# dependencies = ["huggingface_hub", "numpy", "pandas", "pyarrow"]
# ///
"""Count where VLABench's delta actions jump by 2 pi, by task.

VLABench's state and actions hold extrinsic xyz Euler angles in (-pi, pi].
The authors' openpi config pi05_ft_vlabench_primitive trains on actions minus
the state (openpi's DeltaActions), unwrapped, so an action whose angle sits
across the +-pi seam from the state's gives a target near +-2 pi for nearly
the same orientation. This counts, for the 10-step action chunks of VLABench's
fine-tuning dataset, how often an angle's delta passes pi, and how often the
state's angle lies within 0.3 rad of the seam.

A chunk starts at every frame and holds that frame's action and the next 9 of
its episode, fewer at the episode's end. Writes a Markdown table to --out.

Usage:
    uv run scripts/vlabench/roll_wrap.py \\
        --out experiments/vlabench/results/roll_wrap.md
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

REPO = "VLABench/vlabench_primitive_ft_lerobot_video"
REVISION = "9846a2f6bead3873251dc4fe3079359d57326b7c"
CHUNK = 10
SEAM = 0.3
ANGLES = {"roll": 3, "pitch": 4, "yaw": 5}
# Each instruction names its task by one of these phrases (checked to match
# exactly one for all 128 instructions at REVISION).
TASKS = {
    "select_mahjong": "mahjong",
    "select_poker": "poker",
    "select_book": "take the book",
    "select_painting": "painting",
    "select_toy": "giftbox",
    "select_fruit": "plate",
    "select_drink": "fridge",
    "select_chemistry_tube": "solution",
    "insert_flower": "vase",
    "add_condiment": "to the dish",
}
ROOT = Path(__file__).resolve().parents[2]


def task_of(instruction: str) -> str:
    hits = [task for task, phrase in TASKS.items() if phrase in instruction.lower()]
    if len(hits) != 1:
        raise SystemExit(f"{instruction!r} matches {hits}")
    return hits[0]


def load(raw: Path) -> pd.DataFrame:
    snapshot_download(
        REPO,
        repo_type="dataset",
        revision=REVISION,
        local_dir=raw,
        allow_patterns=["meta/**", "data/**"],
        max_workers=16,
    )
    tasks = pd.read_parquet(raw / "meta/tasks.parquet")
    names = dict(zip(tasks["task_index"], tasks.index))
    frames = pd.concat(
        pd.read_parquet(
            f,
            columns=["episode_index", "frame_index", "task_index", "state", "actions"],
        )
        for f in sorted((raw / "data").glob("*/*.parquet"))
    )
    frames = frames.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    frames["task"] = frames["task_index"].map(names).map(task_of)
    return frames


def jumps(frames: pd.DataFrame, dim: int) -> np.ndarray:
    """Whether each frame's chunk has a delta past pi in angle dim."""
    state = np.stack(frames["state"].to_numpy())[:, dim]
    action = np.stack(frames["actions"].to_numpy())[:, dim]
    episode = frames["episode_index"].to_numpy()
    rows = np.arange(len(frames))
    jumped = np.zeros(len(frames), dtype=bool)
    for k in range(CHUNK):
        later = np.minimum(rows + k, len(frames) - 1)
        inside = episode[later] == episode
        jumped |= inside & (np.abs(action[later] - state) > np.pi)
    return jumped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="Markdown to write")
    parser.add_argument(
        "--raw",
        type=Path,
        default=ROOT / "outputs/vlabench/dataset",
        help="where the Hub files are downloaded (shared with the other scripts)",
    )
    args = parser.parse_args()
    frames = load(args.raw)
    for name, dim in ANGLES.items():
        frames[f"{name}_jump"] = jumps(frames, dim)
    state = np.stack(frames["state"].to_numpy())
    frames["roll_at_seam"] = np.abs(np.abs(state[:, ANGLES["roll"]]) - np.pi) < SEAM
    table = frames.groupby("task").agg(
        episodes=("episode_index", "nunique"),
        frames=("episode_index", "size"),
        roll=("roll_jump", "mean"),
        pitch=("pitch_jump", "mean"),
        yaw=("yaw_jump", "mean"),
        seam=("roll_at_seam", "mean"),
    )
    table.loc["all"] = [
        frames["episode_index"].nunique(),
        len(frames),
        frames["roll_jump"].mean(),
        frames["pitch_jump"].mean(),
        frames["yaw_jump"].mean(),
        frames["roll_at_seam"].mean(),
    ]
    lines = [
        "<!-- Generated by scripts/vlabench/roll_wrap.py; do not edit. -->",
        "",
        (
            f"Chunks of {CHUNK} actions in [`{REPO}`](https://huggingface.co/datasets/{REPO})"
            f" (revision `{REVISION[:7]}`) whose delta from the chunk's first state passes"
            f" pi, by angle, and frames whose state roll is within {SEAM} rad of +-pi."
        ),
        "",
        "| Task | Episodes | Frames | Roll jumps | Pitch jumps | Yaw jumps | Roll at the seam |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for task, row in table.sort_values("roll", ascending=False).iterrows():
        if task == "all":
            continue
        lines.append(_row(task, row))
    lines.append(_row("all", table.loc["all"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))


def _row(task: str, row: pd.Series) -> str:
    return (
        f"| {task} | {int(row.episodes)} | {int(row.frames)} | {row.roll:.1%} |"
        f" {row.pitch:.1%} | {row.yaw:.1%} | {row.seam:.1%} |"
    )


if __name__ == "__main__":
    main()
