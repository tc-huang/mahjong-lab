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
# dependencies = ["huggingface_hub", "pandas", "pyarrow"]
# ///
"""Build a local LeRobot dataset of VLABench episodes for lerobot-train.

Downloads VLABench's LeRobot fine-tuning dataset and the normalization stats
of the authors' pi0.5 checkpoint, both at pinned revisions, and writes to
--out a copy that the pinned LeRobot main commit trains on as the authors' openpi config
pi05_ft_vlabench_primitive does:

- every episode's frame table, but the videos only of the episodes whose
  instruction contains --task; train with --dataset.episodes set to the
  indices in --summary;
- the episode table's frame ranges and frame-table files taken from the
  frame tables: at this revision they are wrong for every episode but the
  first (the lengths and the videos are right), so LeRobot's sampler would
  read other episodes' frames;
- the features renamed to LeRobot's (image to observation.images.image,
  state to observation.state, actions to action), the state and action
  dimensions named so that LeRobot's use_relative_actions keeps the gripper
  absolute, as openpi's DeltaActions mask does;
- meta/stats.json's state and action stats replaced by the checkpoint's
  norm_stats.json, which openpi computed over all ten tasks with the actions
  as deltas: the stats openpi normalized with. The dataset's own stats have
  no quantiles, which PI05 normalizes with.

--summary gets the episodes, their frames and the revisions used.

Usage:
    uv run scripts/vlabench/finetune_dataset.py --task mahjong \\
        --out ~/datasets/vlabench_mahjong --summary ~/vlabench_mahjong.json
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download

REPO = "VLABench/vlabench_primitive_ft_lerobot_video"
REVISION = "9846a2f6bead3873251dc4fe3079359d57326b7c"
CHECKPOINT = "VLABench/pi05-primitive-10task"
CHECKPOINT_REVISION = "f658a8bec801aab960fe0ceab370a123b31c1837"
NORM_STATS = "assets/vlabench/vlabench_ft_primitive/norm_stats.json"
RENAME = {
    "image": "observation.images.image",
    "second_image": "observation.images.second_image",
    "wrist_image": "observation.images.wrist_image",
    "state": "observation.state",
    "actions": "action",
}
# Position in the robot's base frame, extrinsic xyz Euler angles, gripper
# (VLABench's scripts/convert_to_lerobot.py).
DIMENSIONS = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
ROOT = Path(__file__).resolve().parents[2]


def fetch(raw: Path, task: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every episode's layout in the frame tables, and the chosen episodes."""
    snapshot_download(
        REPO,
        repo_type="dataset",
        revision=REVISION,
        local_dir=raw,
        allow_patterns=["meta/**", "data/**"],
        max_workers=16,
    )
    layout = frame_layout(raw)
    episodes = select(raw, layout, task)
    snapshot_download(
        REPO,
        repo_type="dataset",
        revision=REVISION,
        local_dir=raw,
        allow_patterns=[
            video_path(row, camera)
            for _, row in episodes.iterrows()
            for camera in cameras()
        ],
        max_workers=16,
    )
    return layout, episodes


def frame_layout(raw: Path) -> pd.DataFrame:
    """Each episode's task, frame range and frame-table file, from the tables."""
    parts = []
    for path in sorted((raw / "data").glob("*/*.parquet")):
        frames = pd.read_parquet(path, columns=["episode_index", "task_index", "index"])
        frames["data/chunk_index"] = int(path.parent.name.removeprefix("chunk-"))
        frames["data/file_index"] = int(path.stem.removeprefix("file-"))
        parts.append(frames)
    layout = (
        pd.concat(parts)
        .groupby("episode_index")
        .agg(
            task_index=("task_index", "first"),
            frames=("index", "size"),
            dataset_from_index=("index", "min"),
            dataset_to_index=("index", "max"),
            **{key: (key, "first") for key in ("data/chunk_index", "data/file_index")},
        )
    )
    layout["dataset_to_index"] += 1
    if not (layout["dataset_to_index"] - layout["dataset_from_index"]).equals(
        layout["frames"]
    ):
        raise SystemExit("An episode's frames are not contiguous in the frame tables")
    return layout


def select(raw: Path, layout: pd.DataFrame, task: str) -> pd.DataFrame:
    """The episodes whose instruction contains task, with their video files.

    The episode table carries no task, so the frame tables give it.
    """
    tasks = pd.read_parquet(raw / "meta/tasks.parquet")
    names = layout["task_index"].map(dict(zip(tasks["task_index"], tasks.index)))
    chosen = layout[names.str.contains(task, regex=False)]
    if chosen.empty:
        raise SystemExit(f"No episode's instruction contains {task!r}")
    table = pd.concat(
        pd.read_parquet(f) for f in sorted((raw / "meta/episodes").glob("*/*.parquet"))
    ).set_index("episode_index")
    return chosen[["frames"]].join(table, how="left")


def cameras() -> list[str]:
    return [k for k, v in RENAME.items() if v.startswith("observation.images.")]


def video_path(row: pd.Series, camera: str, key: str | None = None) -> str:
    chunk = int(row[f"videos/{camera}/chunk_index"])
    file = int(row[f"videos/{camera}/file_index"])
    return f"videos/{key or camera}/chunk-{chunk:03d}/file-{file:03d}.mp4"


def renamed_column(column: str) -> str:
    """videos/image/chunk_index -> videos/observation.images.image/chunk_index."""
    parts = column.split("/")
    if len(parts) == 3 and parts[1] in RENAME:
        parts[1] = RENAME[parts[1]]
    return "/".join(parts)


def norm_stats() -> dict:
    path = hf_hub_download(CHECKPOINT, NORM_STATS, revision=CHECKPOINT_REVISION)
    stats = json.loads(Path(path).read_text())["norm_stats"]
    dims = len(DIMENSIONS)
    return {
        RENAME[key]: {name: values[:dims] for name, values in stats[source].items()}
        for key, source in (("state", "state"), ("actions", "actions"))
    }


def build(raw: Path, out: Path, layout: pd.DataFrame, episodes: pd.DataFrame) -> None:
    if out.exists():
        shutil.rmtree(out)
    (out / "meta").mkdir(parents=True)

    info = json.loads((raw / "meta/info.json").read_text())
    info["features"] = {RENAME.get(k, k): v for k, v in info["features"].items()}
    for key in ("observation.state", "action"):
        info["features"][key]["names"] = DIMENSIONS
    (out / "meta/info.json").write_text(json.dumps(info, indent=4))

    stats = json.loads((raw / "meta/stats.json").read_text())
    stats = {RENAME.get(k, k): v for k, v in stats.items()}
    stats.update(norm_stats())
    (out / "meta/stats.json").write_text(json.dumps(stats, indent=4))

    shutil.copy2(raw / "meta/tasks.parquet", out / "meta/tasks.parquet")
    fixed = [
        "dataset_from_index",
        "dataset_to_index",
        "data/chunk_index",
        "data/file_index",
    ]
    for src in sorted((raw / "meta/episodes").glob("*/*.parquet")):
        frame = pd.read_parquet(src)
        if not frame["length"].equals(
            layout["frames"].reindex(frame["episode_index"]).set_axis(frame.index)
        ):
            raise SystemExit(
                "The episode table's lengths disagree with the frame tables"
            )
        for key in fixed:
            frame[key] = layout[key].reindex(frame["episode_index"]).to_numpy()
        dst = out / src.relative_to(raw)
        dst.parent.mkdir(parents=True, exist_ok=True)
        frame.rename(columns=renamed_column).to_parquet(dst, index=False)

    # The tables' pandas metadata still names the old columns, so it goes.
    for src in sorted((raw / "data").glob("*/*.parquet")):
        table = pq.read_table(src)
        table = table.rename_columns([RENAME.get(c, c) for c in table.column_names])
        dst = out / src.relative_to(raw)
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.replace_schema_metadata(None), dst)

    for _, row in episodes.iterrows():
        for camera in cameras():
            dst = out / video_path(row, camera, RENAME[camera])
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(raw / video_path(row, camera), dst)
            except OSError:
                shutil.copy2(raw / video_path(row, camera), dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True, help="text the instruction contains")
    parser.add_argument("--out", type=Path, required=True, help="the dataset to write")
    parser.add_argument("--summary", type=Path, required=True, help="JSON to write")
    parser.add_argument(
        "--raw",
        type=Path,
        default=ROOT / "outputs/vlabench/dataset",
        help="where the Hub files are downloaded (shared with mahjong_episodes.py)",
    )
    args = parser.parse_args()
    layout, episodes = fetch(args.raw, args.task)
    build(args.raw, args.out, layout, episodes)
    summary = {
        "dataset": REPO,
        "revision": REVISION,
        "norm_stats": f"{CHECKPOINT}@{CHECKPOINT_REVISION}/{NORM_STATS}",
        "task": args.task,
        "episodes": [int(i) for i in episodes.index],
        "frames": int(episodes["frames"].sum()),
    }
    args.summary.write_text(json.dumps(summary))
    print(
        f"{len(episodes)} episodes, {summary['frames']} frames, written to {args.out}"
    )


if __name__ == "__main__":
    main()
