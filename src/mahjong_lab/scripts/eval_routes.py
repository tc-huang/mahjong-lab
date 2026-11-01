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

"""Split a StandRack evaluation's outcomes by the route the scripted policy
takes on each episode's layout: the stand grasp straight off the pad (A),
or the tray grasp, which sets the tile down to grasp it again (B). A policy
trained on one route's demonstrations is judged on that route's layouts.

Run where Newton is, offline, on serve.py's <eval output>/episodes.jsonl:
each row's episode, (seed, environment, episode), is laid out again as the
env lays it (episode_rng), checked against the row's target face, and the
first pick planned from the rest pose, without the policy's variation.
--glyph-upright plans as the policy did before StandSpec.either_end_up,
for a policy trained on the datasets recorded then.

    python -m mahjong_lab.scripts.eval_routes outputs/eval/NAME --faces twos

prints each route's episodes, successes and outcomes, and writes
<eval output>/routes.csv.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from mahjong_lab.layout import read_grasp, read_layout, read_reach, read_stand
from mahjong_lab.scripted.planning import policy_rng
from mahjong_lab.scripted.policy import REST
from mahjong_lab.scripted.rack_policy import StandRackPolicy
from mahjong_lab.scripted.stand_policy import State
from mahjong_lab.tasks.common.sampling import episode_rng
from mahjong_lab.tasks.rack.spec import rack_spec
from mahjong_lab.tasks.stand.sampling import sampler


def route(policy: StandRackPolicy) -> str:
    """The route of the episode policy has just started."""
    pick = policy.picks[0]
    if pick is None:
        return "none"
    return "A" if pick.stand_grasp else "B"


def main() -> None:
    parser = argparse.ArgumentParser(description="StandRack eval outcomes by route.")
    parser.add_argument("eval_dir", type=Path)
    parser.add_argument("--faces", default="twos")
    parser.add_argument("--tiles", type=int, default=7)
    parser.add_argument("--glyph-upright", action="store_true")
    args = parser.parse_args()

    layout = read_layout()
    spec = rack_spec(args.tiles, args.faces)
    lay = sampler(spec, layout, read_reach(), read_grasp(), read_stand())
    arm = np.array(layout.arm.pos)
    z = layout.pad.top_z + layout.tile_size[2] / 2
    either = spec.either_end_up and not args.glyph_upright
    policy = StandRackPolicy(
        layout,
        spec.spot_from_pan_m,
        1,
        coulomb=False,
        either_end_up=either,
    )
    rows = [
        json.loads(line)
        for line in (args.eval_dir / "episodes.jsonl").read_text().splitlines()
    ]
    out = []
    for row in rows:
        seed, env, episode = (int(x) for x in row["episode"])
        target = lay.sample(episode_rng(seed, env, episode)).target
        if target.face_id != row["target"]:
            raise SystemExit(
                f"episode {row['episode']}: laid out {target.face_id}, "
                f"the eval's target was {row['target']}"
            )
        state = State(
            q=REST.copy(),
            tile_pos=np.array([*target.xy, z]) - arm,
            tile_rot=Rotation.from_euler("z", target.yaw).as_matrix(),
        )
        policy.start(0, policy_rng(seed, env, episode), state)
        out.append({**row, "route": route(policy)})

    with open(args.eval_dir / "routes.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "env", "episode", "target", "route", "outcome"])
        for r in out:
            writer.writerow([*r["episode"], r["target"], r["route"], r["outcome"]])
    rule = "glyph upright" if not either else "either end up"
    print(f"{args.eval_dir}: {len(out)} episodes, routes planned {rule}")
    for name in sorted({r["route"] for r in out}):
        mine = [r for r in out if r["route"] == name]
        wins = sum(r["outcome"] == "success" for r in mine)
        outcomes = collections.Counter(r["outcome"] for r in mine)
        print(f"  {name}: {wins}/{len(mine)} succeeded; {dict(outcomes)}")


if __name__ == "__main__":
    main()
