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

"""Rewrite a LeRobot dataset's quantile stats as those of all its frames.

LeRobot 0.6.1 stores, as a dataset's q01 to q99, the count-weighted mean of
each episode's quantiles (datasets.compute_stats.aggregate_feature_stats),
which is not the dataset's quantile: it pulls the tails in. Policies that
normalize by quantiles, pi0 and pi0.5, map [q01, q99] onto [-1, 1] without
clipping, and pi0.5 cuts the normalized state into 256 bins for its prompt,
so every value past the range lands in an end bin. On
tc-huang/mahjong_v1_tray07_twos_dart, 15 to 28 % of each arm joint's state
lay outside it; openpi's compute_norm_stats, which pi0.5 comes from, takes
the quantiles of all frames at once. LeRobot fixed the aggregation on main
after 0.6.1 (huggingface/lerobot#3804) with bounds that take each episode's
extreme quantile, wider than the data's.

lerobot-train normalizes by the dataset's meta/stats.json even when it
starts from a pretrained policy, so this rewrites that file in place: the
quantiles of the chosen features from all frames, np.quantile's, the other
stats as they were. The file as it was is kept beside it as
stats_episode_quantiles.json, and a second run changes nothing.

    uv run python src/data/global_quantiles.py ~/datasets/<name>
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ("observation.state", "action")
QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}
KEPT = "stats_episode_quantiles.json"


def frames(root: Path, feature: str) -> np.ndarray:
    """Every frame's value of feature, (frames, dims)."""
    data = pd.concat(
        pd.read_parquet(p, columns=[feature])
        for p in sorted((root / "data").rglob("*.parquet"))
    )
    return np.stack(data[feature].to_numpy()).astype(np.float64)


def outside(values: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Each dimension's fraction of values below low or above high."""
    return ((values < low) | (values > high)).mean(axis=0)


def rewrite(root: Path, features: tuple[str, ...] = FEATURES) -> dict[str, dict]:
    """Replace the quantiles of features in root's meta/stats.json by those
    of all frames; returns, per feature, the fraction of values outside
    [q01, q99] before and after."""
    path = root / "meta" / "stats.json"
    kept = root / "meta" / KEPT
    if not kept.exists():
        shutil.copyfile(path, kept)
    original = json.loads(kept.read_text())
    stats = json.loads(path.read_text())
    report = {}
    for feature in features:
        values = frames(root, feature)
        for key, q in QUANTILES.items():
            stats[feature][key] = np.quantile(values, q, axis=0).tolist()
        before = outside(
            values,
            np.array(original[feature]["q01"]),
            np.array(original[feature]["q99"]),
        )
        after = outside(
            values, np.array(stats[feature]["q01"]), np.array(stats[feature]["q99"])
        )
        report[feature] = {
            "before": before.round(3).tolist(),
            "after": after.round(3).tolist(),
        }
    path.write_text(json.dumps(stats, indent=4))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rewrite quantile stats from all frames."
    )
    parser.add_argument("root", type=Path, help="the dataset's directory")
    parser.add_argument("--features", nargs="+", default=list(FEATURES))
    args = parser.parse_args()
    for feature, share in rewrite(args.root, tuple(args.features)).items():
        print(
            f"{feature}: outside [q01, q99] per dimension, episode-averaged "
            f"{share['before']}, all frames {share['after']}"
        )


if __name__ == "__main__":
    main()
