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

"""Write the seeds a training dataset's episodes drew from, for every
checkpoint trained on it to carry as training_seeds.json and an evaluation
or a DAgger collection with that checkpoint to stay off them
(cloud/jobs/job_common.py's seed_overlap).

An episode's scene is episode_rng(seed, environment, episode)'s
(mahjong_lab.tasks.common.mdp.events.lay_out), so a run drawing from a
seed none of the training episodes drew from lays none of their scenes
out. The seeds come from the episodes themselves, scene.episode, which a
recording, a DAgger collection and a merge of them all keep; a dataset
without it has seeds null, unknown. Run in the repository's uv
environment:

    uv run python src/data/training_seeds.py ~/datasets/<name> <owner>/<name> \\
        --out training_seeds.json
"""

import argparse
import json
from pathlib import Path

import pandas as pd

FILE = "training_seeds.json"


def held_seeds(root: Path) -> list[int] | None:
    """The seeds the dataset at root's episodes drew from, sorted; None if
    it does not say."""
    seeds: set[int] = set()
    for path in sorted((root / "data").rglob("*.parquet")):
        try:
            # pyarrow's threads hung this process at exit on macOS, one run
            # in three; the column is small enough to read on one thread.
            frames = pd.read_parquet(path, columns=["scene.episode"], use_threads=False)
        except (KeyError, ValueError):
            return None
        seeds.update(int(e[0]) for e in frames["scene.episode"])
    return sorted(seeds)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write the seeds a training dataset's episodes drew from."
    )
    parser.add_argument("root", type=Path, help="the training dataset")
    parser.add_argument("repo", nargs="?", default=None, help="its Hub repo")
    parser.add_argument("--out", type=Path, default=Path(FILE))
    args = parser.parse_args()
    seeds = held_seeds(args.root)
    out = {"dataset": args.repo or str(args.root), "seeds": seeds}
    args.out.write_text(json.dumps(out) + "\n")
    print(
        f"{args.out}: {len(seeds)} seeds"
        if seeds is not None
        else f"{args.out}: unknown"
    )


if __name__ == "__main__":
    main()
