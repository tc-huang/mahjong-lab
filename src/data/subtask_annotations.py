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

"""Write rule-based subtask annotations into a StandRack LeRobot dataset.

LeRobot 0.7's subtask recipes (configs/recipes/subtask.yaml, which
FineART-VLA trains on) need persistent rows of style "subtask" in each
frame's language_persistent column. LeRobot's own annotator asks a VLM for
them; a scripted StandRack recording does not need one, since the events
that split its episodes are in the data:

- a hold is a run of frames whose commanded gripper (action[:, 5]) is below
  CLOSED, about 0 to 0.81 when closed against 17.2 half-open and 27.9 open;
- a lift is the first frame from a hold's start on which the target tile
  (row 0 of scene.tile_pose, position in metres) is LIFT above its height
  at that start;

both as data.subtask_stages defines them, which serve.py's online tracker
shares.

The expert picks the tile, stands it up at the stand spot, sometimes sets it
down and regrasps it there, then picks the standing tile and puts it in the
rack, so every episode has two or more holds, the last one carrying the tile
from the stand spot to the rack. The five subtasks start at frame 0, the
first hold's lift, the release of the second-to-last hold, the last hold's
lift and its release.

The rows are staged with LeRobot's steerable annotation pipeline
(EpisodeStaging, module "plan"), checked by its StagingValidator and written
by its LanguageColumnsWriter, which rewrites data/*.parquet in place; the
language features are then merged into meta/info.json as LeRobot's Executor
does. meta/subtask_annotations.json records the method, its thresholds, the
source and each episode's event frames. A second run writes the same rows.

    uv run python src/data/subtask_annotations.py dataset/<name> \\
        --source-repo <hub repo id> --source-revision <commit>
"""

import argparse
import json
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from lerobot.annotations.steerable_pipeline.reader import EpisodeRecord, iter_episodes
from lerobot.annotations.steerable_pipeline.staging import EpisodeStaging
from lerobot.annotations.steerable_pipeline.validator import StagingValidator
from lerobot.annotations.steerable_pipeline.writer import LanguageColumnsWriter
from lerobot.datasets.io_utils import load_info, write_info
from lerobot.datasets.language import language_feature_info

from data.subtask_stages import CLOSED, LIFT, SUBTASKS, holds, lift, tile_name

GRIPPER = 5
SIDECAR = "subtask_annotations.json"
METHOD = (
    "holds: runs of frames with action[:, 5] < closed_below; lift: first frame"
    " from a hold's start with target tile z > z at that start + lift_m."
    " Subtasks start at frame 0, the first hold's lift, the end of the"
    " second-to-last hold, the last hold's lift and the end of the last hold."
)


@dataclass
class Events:
    """One episode's event frames, as frame offsets within the episode."""

    frames: int
    holds: list[tuple[int, int]]
    first_lift: int
    stand_release: int
    final_lift: int
    place_release: int

    def starts(self) -> tuple[int, ...]:
        """The five subtasks' start frames."""
        return (
            0,
            self.first_lift,
            self.stand_release,
            self.final_lift,
            self.place_release,
        )


def events(gripper: np.ndarray, height: np.ndarray) -> Events:
    """StandRack's event frames from the commanded gripper and the target
    tile's height; raises ValueError when the episode does not fit them."""
    found = holds(gripper)
    if len(found) < 2:
        raise ValueError(f"{len(found)} holds, need 2 or more")
    first_lift = lift(height, found[0][0])
    final_lift = lift(height, found[-1][0])
    if first_lift is None or final_lift is None:
        raise ValueError("the tile never rises during the first or last hold")
    result = Events(
        frames=len(gripper),
        holds=found,
        first_lift=first_lift,
        stand_release=found[-2][1],
        final_lift=final_lift,
        place_release=found[-1][1],
    )
    starts = result.starts()
    if not all(a < b for a, b in zip(starts, (*starts[1:], len(gripper)))):
        raise ValueError(f"event frames {starts} are not increasing within the episode")
    return result


def subtask_rows(
    record: EpisodeRecord, found: Events, name: str
) -> list[dict[str, object]]:
    """The episode's persistent subtask rows, each stamped with its start
    frame's own timestamp from the parquet."""
    return [
        {
            "role": "assistant",
            "content": text.format(name=name),
            "style": "subtask",
            "timestamp": float(record.frame_timestamps[start]),
            "tool_calls": None,
        }
        for text, start in zip(SUBTASKS, found.starts(), strict=True)
    ]


def episode_events(records: list[EpisodeRecord]) -> dict[int, Events | str]:
    """Each episode's events, or the reason it fits no rule; each parquet
    shard's two columns are read once."""
    by_path: dict[Path, list[EpisodeRecord]] = defaultdict(list)
    for record in records:
        by_path[record.data_path].append(record)
    result: dict[int, Events | str] = {}
    for path, shard in by_path.items():
        table = pq.read_table(path, columns=["action", "scene.tile_pose"])
        action = np.stack(table.column("action").to_numpy(zero_copy_only=False))
        poses = table.column("scene.tile_pose").to_pylist()
        for record in shard:
            rows = slice(record.row_offset, record.row_offset + record.row_count)
            height = np.array([pose[0][2] for pose in poses[rows]], dtype=np.float64)
            try:
                result[record.episode_index] = events(action[rows, GRIPPER], height)
            except ValueError as error:
                result[record.episode_index] = str(error)
    return result


def tool_commit() -> str:
    """This file's git commit, marked -dirty when it differs from it."""
    here = Path(__file__).resolve().parent

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=here, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--", Path(__file__).name)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("-dirty" if dirty else "")


def add_language_features(root: Path) -> None:
    """Merge the language columns' features into meta/info.json, as LeRobot's
    annotation Executor._ensure_annotation_metadata_in_info does, without
    the say tool, which no row here calls."""
    info = load_info(root)
    merged = {**info.features, **language_feature_info()}
    if merged != info.features:
        info.features = merged
        write_info(info, root)


def annotate(
    root: Path, source_repo: str | None = None, source_revision: str | None = None
) -> dict[int, Events | str]:
    """Write the subtask rows into root's parquet shards and its metadata;
    returns each episode's events, or why it fits no rule. Writes nothing
    unless every episode fits."""
    records = list(iter_episodes(root))
    if not records:
        raise ValueError(f"no episodes under {root / 'data'}")
    found = episode_events(records)
    fitted = {e: ev for e, ev in found.items() if isinstance(ev, Events)}
    if len(fitted) < len(found):
        return found
    with tempfile.TemporaryDirectory(prefix="subtask_staging_") as staging:
        staging_dir = Path(staging)
        for record in records:
            rows = subtask_rows(
                record, fitted[record.episode_index], tile_name(record.episode_task)
            )
            EpisodeStaging(staging_dir, record.episode_index).write("plan", rows)
        report = StagingValidator().validate(records, staging_dir)
        if not report.ok:
            raise RuntimeError(f"staging validation failed: {report.errors[:5]}")
        LanguageColumnsWriter().write_all(records, staging_dir, root)
    add_language_features(root)
    sidecar = {
        "method": METHOD,
        "thresholds": {
            "gripper_action_index": GRIPPER,
            "closed_below": CLOSED,
            "lift_m": LIFT,
        },
        "subtasks": list(SUBTASKS),
        "source": {"repo_id": source_repo, "revision": source_revision},
        "tool_commit": tool_commit(),
        "episodes": {
            str(e): {
                **{k: v for k, v in asdict(ev).items() if k != "holds"},
                "holds": len(ev.holds),
                "hold_frames": [list(h) for h in ev.holds],
            }
            for e, ev in sorted(fitted.items())
        },
    }
    (root / "meta" / SIDECAR).write_text(json.dumps(sidecar, indent=2) + "\n")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write rule-based subtask annotations into a StandRack dataset."
    )
    parser.add_argument("root", type=Path, help="the dataset's directory")
    parser.add_argument("--source-repo", help="the Hub repo the copy came from")
    parser.add_argument("--source-revision", help="the Hub commit it came from")
    args = parser.parse_args()
    found = annotate(args.root, args.source_repo, args.source_revision)
    failed = {e: why for e, why in found.items() if isinstance(why, str)}
    if failed:
        for episode, why in sorted(failed.items()):
            print(f"episode {episode}: {why}")
        raise SystemExit(f"{len(failed)} episodes fit no rule; nothing was written")
    counts: dict[int, int] = defaultdict(int)
    for ev in found.values():
        if isinstance(ev, Events):
            counts[len(ev.holds)] += 1
    print(
        f"annotated {len(found)} episodes; episodes by hold count "
        f"{dict(sorted(counts.items()))}"
    )


if __name__ == "__main__":
    main()
