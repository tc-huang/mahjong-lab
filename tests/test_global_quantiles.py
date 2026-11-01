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

import json

import numpy as np
import pandas as pd
import pytest

from data.global_quantiles import KEPT, rewrite


@pytest.fixture
def dataset(tmp_path):
    """Two episodes far apart, as a joint that each episode turns its own
    way, with stats whose quantiles average the episodes'."""
    rng = np.random.default_rng(0)
    episodes = [rng.normal(-50, 5, (200, 2)), rng.normal(50, 5, (100, 2))]
    values = np.concatenate(episodes).astype(np.float32)
    data = tmp_path / "data" / "chunk-000"
    data.mkdir(parents=True)
    pd.DataFrame(
        {"observation.state": list(values), "action": list(values + 1)}
    ).to_parquet(data / "file-000.parquet")
    counts = np.array([[len(e)] for e in episodes])

    def averaged(x):
        return {
            "mean": x.mean(0).tolist(),
            "std": x.std(0).tolist(),
            **{
                k: (
                    np.quantile(x[: len(episodes[0])], q, axis=0) * counts[0]
                    + np.quantile(x[len(episodes[0]) :], q, axis=0) * counts[1]
                ).tolist()
                for k, q in (
                    ("q01", 0.01),
                    ("q10", 0.1),
                    ("q50", 0.5),
                    ("q90", 0.9),
                    ("q99", 0.99),
                )
            },
        }

    stats = {
        "observation.state": averaged(values.astype(np.float64)),
        "action": averaged(values.astype(np.float64) + 1),
        "observation.images.front_cam": {"mean": [[[0.5]]], "q01": [[[0.1]]]},
    }
    for f in ("observation.state", "action"):
        for k in ("q01", "q10", "q50", "q90", "q99"):
            stats[f][k] = (np.array(stats[f][k]) / counts.sum()).tolist()
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "stats.json").write_text(json.dumps(stats))
    return tmp_path, values.astype(np.float64)


def test_quantiles_become_those_of_all_frames(dataset):
    root, values = dataset
    rewrite(root)
    stats = json.loads((root / "meta" / "stats.json").read_text())
    np.testing.assert_allclose(
        stats["observation.state"]["q01"], np.quantile(values, 0.01, axis=0)
    )
    np.testing.assert_allclose(
        stats["action"]["q99"], np.quantile(values + 1, 0.99, axis=0)
    )


def test_other_stats_and_features_are_kept(dataset):
    root, _ = dataset
    before = json.loads((root / "meta" / "stats.json").read_text())
    rewrite(root)
    after = json.loads((root / "meta" / "stats.json").read_text())
    assert after["observation.state"]["mean"] == before["observation.state"]["mean"]
    assert after["observation.state"]["std"] == before["observation.state"]["std"]
    assert (
        after["observation.images.front_cam"] == before["observation.images.front_cam"]
    )
    assert json.loads((root / "meta" / KEPT).read_text()) == before


def test_averaged_quantiles_leave_values_out_and_global_ones_do_not(dataset):
    root, _ = dataset
    report = rewrite(root)["observation.state"]
    assert min(report["before"]) > 0.1
    # 1 % below q01 and 1 % above q99, as quantiles of all frames leave.
    assert max(report["after"]) <= 0.021


def test_a_second_run_changes_nothing(dataset):
    root, _ = dataset
    rewrite(root)
    first = (root / "meta" / "stats.json").read_text()
    kept = (root / "meta" / KEPT).read_text()
    rewrite(root)
    assert (root / "meta" / "stats.json").read_text() == first
    assert (root / "meta" / KEPT).read_text() == kept
