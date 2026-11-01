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

"""Run where Newton is: eval_routes splits a StandRack evaluation by the
route the scripted policy takes on each episode's layout."""

import csv
import json
import sys

import pytest

pytest.importorskip("newton")

from mahjong_lab.layout import read_grasp, read_layout, read_reach, read_stand
from mahjong_lab.scripts import eval_routes
from mahjong_lab.tasks.common.sampling import episode_rng
from mahjong_lab.tasks.rack.spec import rack_spec
from mahjong_lab.tasks.stand.sampling import sampler

SEED = 1_000_000
"""serve.py's evaluation seed."""
EPISODES = [(SEED, env, 0) for env in range(4)]


def target(episode):
    lay = sampler(
        rack_spec(7, "twos"), read_layout(), read_reach(), read_grasp(), read_stand()
    )
    return lay.sample(episode_rng(*episode)).target.face_id


def run(tmp_path, monkeypatch, rows, *flags):
    (tmp_path / "episodes.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n"
    )
    monkeypatch.setattr(sys, "argv", ["eval_routes", str(tmp_path), *flags])
    eval_routes.main()
    with open(tmp_path / "routes.csv") as f:
        return list(csv.DictReader(f))


@pytest.mark.sim
def test_every_episode_gets_a_route_and_keeps_its_outcome(tmp_path, monkeypatch):
    rows = [
        {"episode": list(e), "target": target(e), "outcome": o}
        for e, o in zip(EPISODES, ("success", "pushed", "time_out", "dropped"))
    ]
    out = run(tmp_path, monkeypatch, rows)
    assert [r["outcome"] for r in out] == [r["outcome"] for r in rows]
    assert {r["route"] for r in out} <= {"A", "B"}


def test_a_target_the_layout_does_not_lay_out_is_refused(tmp_path, monkeypatch):
    wrong = "dots_2" if target(EPISODES[0]) != "dots_2" else "bamboo_2"
    rows = [{"episode": list(EPISODES[0]), "target": wrong, "outcome": "pushed"}]
    with pytest.raises(SystemExit, match="laid out"):
        run(tmp_path, monkeypatch, rows)
