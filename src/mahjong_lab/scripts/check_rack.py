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

"""Check that the rack policy plans a standing tile into the rack, and
measure what the rack tasks judge it by.

Runs in Isaac Lab's environment, which has Newton. --write measures and
writes rack.json (read by mahjong_lab.layout.read_rack); without it, the
check reads rack.json and exits with 1 if an episode cannot be planned or
a measured value moved:

    python -m mahjong_lab.scripts.check_rack --write assets/scenes/mahjong/rack.json
    python -m mahjong_lab.scripts.check_rack

The policy (scripted.rack_policy) plans EPISODES episodes from about rest,
each tile standing at the stand spot off by up to OFFSET_M and turned by up
to TURN_DEG, the ranges a top grasp of a standing tile was checked for on
2026-10-11; plainly, and detouring and varying as the tray policy's best
demonstrations do. The tile is taken to sit in the hand where the grasp
holds it. It measures:

- held_center_in_gripper_m: where the rack grasp holds a tile's center,
  for the env to tell the tile in the hand.
- released_rad: how far the jaws open for a tile held across its
  thickness to count as let go: the tray task's spare, 0.12 rad over the
  0.098 its jaws stop at on a held tile, over where these jaws stop on
  either engine, RACK_HELD_RAD. The arm's own colliders put a 17 mm gap at 0.015 rad,
  short of what the engine holds, so the reading is measured instead.
- keep_out_m: where a tile let go in or near the rack is not dropped:
  the rack's footprint grown by a tile's length and the stand task's
  margin, so a tile that topples out of the groove onto the rack's edge
  times out rather than counting as dropped; the pad left out, where the
  room would reach the decoys.

Rerun it when the rack, the stand spot, the arm, the grasp or the policy's
moves change.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon, box

from mahjong_lab import holds
from mahjong_lab.layout import read_layout
from mahjong_lab.tasks.reach.spec import CONTROL_HZ
from mahjong_lab.tasks.stand.spec import StandSpec

EPISODES = 32
"""Episodes planned per mode."""
OFFSET_M = 0.005
"""How far the standing tile's center lies off the spot, along x and y."""
TURN_DEG = 10.0
"""How far its face turns from the pan axis."""
START_DEG = 5.0
"""How far each joint starts off rest, as the recordings start it."""
TRAY_RELEASED_RAD = 0.12
"""The tray task's released_rad (tasks.tray.spec), for a tile 22 mm wide."""
TRAY_HELD_RAD = 0.098
"""Where the tray task's jaws stop on a held tile (tasks.tray.spec)."""
RACK_HELD_RAD = 0.026
"""Where the rack grasp's jaws stop on a tile held across its thickness,
the higher of the two engines': scripts/run_rack on PhysX, 2026-10-21,
0.025 to 0.026 over Rack7TwosFaces' 128 episodes; on Newton, 2026-10-20,
-0.018 to -0.016 over 16. From Newton's alone, a tile still held in the
jaws on PhysX counted as let go."""
STILL_STEPS = holds.LIMIT_STEPS
"""The most steps a plan may hold still outside gripper motion:
holds.LIMIT_STEPS, the datasets', which the tray task's best recordings
passed, the 10 steps a learned policy runs between replans."""
TOLERANCE = 1e-6
MODES = {"plain": (False, False), "detour": (True, False), "vary": (False, True)}


def released_rad() -> float:
    """The gripper's reading on a held tile and the tray task's spare over
    its own: the jaws held open that much further let a tile go."""
    return RACK_HELD_RAD + TRAY_RELEASED_RAD - TRAY_HELD_RAD


def footprint(layout) -> Polygon:
    """The rack's footprint in the scene's frame."""
    rack = layout.rack
    sx, sy, _ = rack.size
    corners = np.array([[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy]]) / 2
    turn = Rotation.from_quat(rack.pose.rot).as_matrix()[:2, :2]
    return Polygon(corners @ turn.T + np.array(rack.pose.pos[:2]))


def standing(layout, rng: np.random.Generator):
    """A tile standing at the stand spot, off by up to OFFSET_M and turned
    by up to TURN_DEG, in the arm's frame: its center and rotation."""
    pan = np.array(layout.pan_axis_xy)
    spot = pan + np.array(StandSpec(num_tiles=1).spot_from_pan_m)
    to_arm = (pan - spot) / np.linalg.norm(pan - spot)
    face = Rotation.from_euler("z", rng.uniform(-TURN_DEG, TURN_DEG), degrees=True)
    face = face.apply([*to_arm, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    center = np.array(
        [*(spot + rng.uniform(-OFFSET_M, OFFSET_M, 2)), layout.table_top_z]
    )
    center[2] += layout.tile_size[1] / 2
    return center - np.array(layout.arm.pos), np.column_stack(
        [np.cross(up, face), up, face]
    )


def still_steps(moves) -> int:
    """The longest run of steps in moves whose joints and gripper do not
    move, by holds.STILL_DEG."""
    longest = run = 0
    for held in holds.still(np.degrees(moves.q)):
        run = run + 1 if held else 0
        longest = max(longest, run)
    return longest


def plan(mode: str) -> tuple[list[float], list[str], int]:
    """Plan EPISODES episodes in mode: their lengths [s], why any failed,
    and the longest still run."""
    from mahjong_lab.scripted.rack_policy import RackPolicy, rack_held_center
    from mahjong_lab.scripted.stand_policy import State

    layout = read_layout()
    detour, vary = MODES[mode]
    policy = RackPolicy(
        layout,
        StandSpec(num_tiles=1).spot_from_pan_m,
        1,
        coulomb=True,
        detour=detour,
        vary=vary,
    )
    rest = policy.goal[0].copy()
    seconds, failures, still = [], [], 0
    for episode in range(EPISODES):
        rng = np.random.default_rng(episode)
        center, rot = standing(layout, rng)
        start = rest + np.radians(rng.uniform(-START_DEG, START_DEG, len(rest)))
        start[-1] = rest[-1]
        policy.start(0, np.random.default_rng([episode, 1]), State(start, center, rot))
        pick = policy.moves[0]
        if pick is None:
            failures.append(f"{mode} {episode}: {policy.failures[0]}")
            continue
        lifted = pick.q[-1]
        origin, turn = policy.kinematics.gripper_pose(lifted[None].astype(np.float32))
        held = rack_held_center(
            layout, policy.kinematics, policy.draws[0].fixed_jaw_gap
        )
        # The lift is straight up: the tile keeps its turn.
        lifted_state = State(lifted, origin[0] + turn[0].apply(held), rot)
        policy.goal[0] = lifted
        episode_moves = policy.episodes[0]
        assert episode_moves is not None
        try:
            place = episode_moves.send(lifted_state)
        except StopIteration:
            failures.append(f"{mode} {episode}: {policy.failures[0]}")
            continue
        seconds.append((len(pick.q) + len(place.q)) / CONTROL_HZ)
        still = max(still, still_steps(pick), still_steps(place))
    return seconds, failures, still


def measure() -> dict:
    from mahjong_lab.scripted.kinematics import SEEDS, ArmKinematics
    from mahjong_lab.scripted.rack_policy import FIXED_JAW_GAP, rack_held_center

    layout = read_layout()
    kinematics = ArmKinematics(layout, batch=SEEDS)
    margin = StandSpec(num_tiles=1).keep_out_margin_m
    room = footprint(layout).buffer(layout.tile_size[1] + margin, join_style="mitre")
    (cx, cy), (sx, sy) = layout.pad.center_xy, layout.pad.size_xy
    room = room.difference(box(cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2))
    return {
        "held_center_in_gripper_m": rack_held_center(
            layout, kinematics, FIXED_JAW_GAP
        ).tolist(),
        "released_rad": released_rad(),
        "keep_out_m": [list(p) for p in room.exterior.coords[:-1]],
        "keep_out_margin_m": margin,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--write", type=Path, help="write rack.json here")
    args = parser.parse_args()
    import warp as wp

    wp.config.quiet = True
    ok = True
    episodes = {}
    for mode in MODES:
        seconds, failures, still = plan(mode)
        episodes[mode] = {
            "planned": len(seconds),
            "of": EPISODES,
            "seconds": [min(seconds, default=0.0), max(seconds, default=0.0)],
            "longest_still_steps": still,
        }
        print(
            f"{mode}: planned {len(seconds)}/{EPISODES}, "
            f"{min(seconds, default=0):.1f} to {max(seconds, default=0):.1f} s, "
            f"longest still {still} steps"
        )
        for failure in failures:
            print(f"  failed: {failure}")
        ok &= not failures and still <= STILL_STEPS
    measured = measure()
    print(
        f"held center {np.round(measured['held_center_in_gripper_m'], 4)}, "
        f"released {measured['released_rad']:.3f} rad, "
        f"room {len(measured['keep_out_m'])} corners"
    )
    if args.write:
        args.write.write_text(
            json.dumps({**measured, "episodes": episodes}, indent=2) + "\n"
        )
        print(f"wrote {args.write}")
    else:
        known = json.loads((read_layout().assets_dir / "rack.json").read_text())
        for key in ("held_center_in_gripper_m", "released_rad"):
            if not np.allclose(known[key], measured[key], atol=TOLERANCE):
                print(f"{key} moved: {known[key]} -> {measured[key]}")
                ok = False
        if (
            not Polygon(known["keep_out_m"])
            .buffer(TOLERANCE)
            .contains(Polygon(measured["keep_out_m"]))
        ):
            print("the room grew past rack.json's")
            ok = False
    print("ok" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
