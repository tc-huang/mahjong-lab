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

"""Check a recorded LeRobot dataset before it leaves the recording
instance (cloud/jobs/record.py): the episode count, each video as long as
its episode, and sampled frames of six episodes not blank and in their
episode; prints the episode lengths. Exits 1 on the first failure. Run in
the repository's uv environment, PYTHONPATH=src:

    uv run python src/data/check_dataset.py ROOT EPISODES
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lerobot.datasets import LeRobotDataset

from data.isaaclab_to_lerobot import check_videos

root, want = Path(sys.argv[1]), int(sys.argv[2])
info = json.loads((root / "meta/info.json").read_text())
print(
    f"episodes {info['total_episodes']}, frames {info['total_frames']}, fps {info['fps']}"
)
assert info["total_episodes"] == want, f"{info['total_episodes']} episodes, not {want}"
check_videos(root, info["fps"])
print("videos: every one as long as its episode")
episodes = pd.concat(
    pd.read_parquet(p) for p in sorted((root / "meta/episodes").rglob("*.parquet"))
)
lengths = episodes["length"].to_numpy()
print(
    f"length frames: min {lengths.min()}, median {int(np.median(lengths))}, max {lengths.max()}"
)
ds = LeRobotDataset("local/check", root=root)
cameras = [k for k in ds.meta.features if k.startswith("observation.images.")]
for e in np.linspace(0, want - 1, 6).astype(int):
    start = int(ds.meta.episodes["dataset_from_index"][e])
    end = int(ds.meta.episodes["dataset_to_index"][e])
    for i in (start, (start + end) // 2, end - 1):
        item = ds[i]
        assert int(item["episode_index"]) == e
        for c in cameras:
            frame = item[c].float()
            assert frame.std() > 0.02, f"episode {e} frame {i} {c} is blank"
print(f"sampled frames of 6 episodes: none blank, {cameras}")
print("[check] PASSED")
