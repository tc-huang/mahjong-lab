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

"""Acceptance of the rack tasks' scripted policy: run it and count how its
episodes end, how each tile sat in the rack, and how still the arm held.

Runs in Isaac Lab's environment:

    python -m mahjong_lab.scripts.run_rack --task rack --faces red --envs 4 --episodes 2
    python -m mahjong_lab.scripts.run_rack --physics isaacsim_physx --device cuda:0 \\
        --task rack --faces twos --envs 16 --episodes 8 --detour --vary --start-still

The cameras are left out, as the policy reads the env's state, not images.
Prints how the episodes ended and how long the successful ones took; how
each successful tile sat, a step before its episode ended, in the rack's
frame as v0's Rack.seat measures it: its height and lean against seated,
its face's turn and its gap to the stop; the gripper joint's reading while
the jaws held the tile, against rack.json's released_rad; the longest
stretch of goals held still outside the jaws' motion, the start's still
steps and the episode's end left out, against STILL_STEPS; and the
solver's peak use, which only MuJoCo-Warp has. Exits with 1 if an episode
did not succeed, a stretch ran longer or a buffer would have overflowed.
"""

import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from mahjong_lab.holds import LIMIT_STEPS, longest_hold
from mahjong_lab.layout import read_layout
from mahjong_lab.runtime import (
    PHYSICS,
    SolverUse,
    fail_inside,
    outcome,
    session,
    task_cfg,
)
from mahjong_lab.tasks.common.spec import CONTROL_HZ
from mahjong_lab.tasks.rack.config.so101 import TASKS, task_id

STILL_STEPS = LIMIT_STEPS
"""The most steps a varying policy's goals may hold still outside the jaws'
motion: holds.LIMIT_STEPS, the datasets', which the tray task's best
recordings passed, the 10 steps a learned policy runs between replans. A
plain policy keeps the stand policy's wait for the tile to rock onto its
end, and is not held to it."""
START_STILL_STEPS = 10
"""--start-still's hold, as many steps as recording drops at each
episode's start (record.py's --skip-frames)."""


KINDS = {"rack": "Rack", "stand_rack": "StandRack"}
"""--task's choices, and the kind of rack task each runs."""
NUM_TILES = {faces: n for _, n, faces in TASKS}
"""Each face set's tiles, as the rack tasks lay them out."""


@dataclass
class Result:
    ended: Counter = field(default_factory=Counter)
    seconds: list[float] = field(default_factory=list)
    """How long each successful episode took [s]."""
    seats: list[np.ndarray] = field(default_factory=list)
    """Each successful tile's height against seated [m], lean against the
    groove's [deg], face turn [deg] and gap to the stop [m]."""
    held_rad: list[float] = field(default_factory=list)
    """The gripper joint's reading while each episode's jaws held the
    tile lifted [rad]."""
    still: list[int] = field(default_factory=list)
    """Each episode's longest still stretch [steps]."""
    failures: list[str] = field(default_factory=list)
    solver: SolverUse | None = None
    wall: float = 0.0


def seats(env, layout) -> np.ndarray:
    """Each environment's target as v0's Rack.seat measures it in the
    rack's frame: height against seated [m], lean against the groove's
    [deg], face turn from square to the rack [deg] and gap from the stop
    [m], (envs, 4)."""
    from isaaclab.utils.math import matrix_from_quat
    from scipy.spatial.transform import Rotation

    from mahjong_lab.tasks.common.mdp.events import episode_term

    rack = layout.rack
    turn = Rotation.from_quat(rack.pose.rot).as_matrix()
    tiles = env.scene["tiles"].data
    body = episode_term(env).on_pad[:, 0]
    rows = np.arange(env.num_envs)
    pos = (
        (tiles.body_link_pos_w.torch[rows, body] - env.scene.env_origins).cpu().numpy()
    )
    rot = matrix_from_quat(tiles.body_link_quat_w.torch[rows, body]).cpu().numpy()
    center = (pos - np.array(rack.pose.pos)) @ turn
    local = turn.T @ rot
    offset = center[:, [0, 2]] - np.array(rack.floor_origin_xz)
    height = offset @ np.array(rack.floor_normal_xz) - layout.tile_size[1] / 2
    up, face = local[:, :, 1], local[:, :, 2]
    lean = np.degrees(np.arctan2(up[:, 0], up[:, 2])) - rack.lean_deg
    face_turn = np.degrees(np.arctan2(face[:, 1], -face[:, 0]))
    gap = rack.stop_face_y - center[:, 1] - layout.tile_size[0] / 2
    return np.column_stack([height, lean, face_turn, gap])


def longest_still(goals: list[np.ndarray], skip: int) -> int:
    """The longest run of steps, after the first skip, whose arm joints and
    gripper both hold still by holds.STILL_DEG, the episode's last move
    left out: an episode ends at rest, waiting out its success's second."""
    q = np.array(goals[skip:])
    if len(q) < 2:
        return 0
    return longest_hold(np.degrees(q))[0]


def run(args) -> Result:
    # The policy's Newton imports pxr, which must wait for the session's Kit.
    from isaaclab.envs import ManagerBasedRLEnv

    from mahjong_lab.scripted.bridge import episodes_ended, joint_positions
    from mahjong_lab.scripted.grasp import VARY_SPREAD_M
    from mahjong_lab.scripted.rack_bridge import rack_expert

    layout = read_layout()
    cfg = task_cfg(
        task_id(KINDS[args.task], NUM_TILES[args.faces], args.faces),
        num_envs=args.envs,
        physics=args.physics,
        device=args.device,
        seed=args.seed,
        cameras=False,
        start_offset_deg=args.start_offset_deg,
        grasp_spread_m=VARY_SPREAD_M if args.vary else 0.0,
    )
    cfg.target_radius_m = args.target_radius
    env = ManagerBasedRLEnv(cfg)
    result = Result()
    start = time.time()
    still = START_STILL_STEPS if args.start_still else 0
    try:
        expert = rack_expert(
            env,
            layout,
            detour=args.detour,
            vary=args.vary,
            start_still_steps=still,
        )
        policy = expert.policy
        solver = result.solver = SolverUse(env, physics=args.physics)
        left = np.full(args.envs, args.episodes)
        steps = np.zeros(args.envs, dtype=int)
        goals: list[list[np.ndarray]] = [[] for _ in range(args.envs)]
        held: list[list[float]] = [[] for _ in range(args.envs)]
        lifted = np.zeros(args.envs, dtype=bool)
        before = seats(env, layout)
        phases = [policy.phase(e) for e in range(args.envs)]
        env.reset()
        started_env_ids = list(range(args.envs))
        while left.any():
            expert.reset(started_env_ids)
            _, _, terminated, truncated, _ = env.step(
                expert.pushed(expert.select_action())
            )
            solver.update()
            steps += 1
            q = joint_positions(env, list(range(args.envs)))
            for e in range(args.envs):
                goals[e].append(policy.goal[e].copy())
                # The last lift's: a StandRack episode lifts the tile off
                # the pad, across its width, before the rack's lift.
                if phases[e] == "lifted":
                    if not lifted[e]:
                        held[e] = []
                    held[e].append(float(q[e, -1]))
                lifted[e] = phases[e] == "lifted"
            ended = episodes_ended(terminated, truncated)
            for e in ended:
                if left[e]:
                    how = outcome(env, e)
                    result.ended[how] += 1
                    result.still.append(longest_still(goals[e], still))
                    if how == "success":
                        # Only a racked tile's last lift was the rack's.
                        if held[e]:
                            result.held_rad.append(float(np.median(held[e])))
                        result.seconds.append(steps[e] / CONTROL_HZ)
                        result.seats.append(before[e])
                    else:
                        why = policy.failures[e]
                        height, lean, turn, gap = before[e]
                        result.failures.append(
                            f"env {e} episode {args.episodes - left[e]}: {how} at "
                            f"step {steps[e]}, {phases[e]}"
                            + (f" ({why})" if why else "")
                            + f"; tile height {height * 1000:+.1f} mm, lean "
                            f"{lean:+.1f} deg, face {turn:+.1f} deg, gap "
                            f"{gap * 1000:+.1f} mm"
                        )
                    left[e] -= 1
                steps[e] = 0
                goals[e], held[e], lifted[e] = [], [], False
            before = seats(env, layout)
            phases = [policy.phase(e) for e in range(args.envs)]
            started_env_ids = ended
    finally:
        env.close()
    result.wall = time.time() - start
    return result


def spread(values, scale: float = 1.0, digits: int = 1) -> str:
    values = list(values)
    if not values:
        return "-"
    return f"{min(values) * scale:.{digits}f} to {max(values) * scale:.{digits}f}"


def report(r: Result, args) -> bool:
    """Prints r; whether the run passed."""
    from mahjong_lab.layout import read_rack

    kind = KINDS[args.task]
    print(
        f"{task_id(kind, NUM_TILES[args.faces], args.faces)}, {args.physics} on {args.device}"
    )
    print("ended:", ", ".join(f"{k} {v}" for k, v in sorted(r.ended.items())))
    print(f"success s: {spread(r.seconds)}")
    seated = np.array(r.seats) if r.seats else np.zeros((0, 4))
    print(f"height mm: {spread(seated[:, 0], 1000, 2)}")
    print(f"lean deg: {spread(seated[:, 1])}")
    print(f"face turn deg: {spread(seated[:, 2])}")
    print(f"gap to stop mm: {spread(seated[:, 3], 1000)}")
    released = read_rack().released_rad
    print(
        f"gripper holding rad: {spread(r.held_rad, digits=3)}"
        f" (released at {released:.3f})"
    )
    longest = max(r.still, default=0)
    print(f"longest still steps: {longest}")
    used = r.solver
    if used is not None and used.constraints is not None:
        print(f"peak constraints {used.constraints}, contacts {used.contacts:.1f}")
    for failure in r.failures:
        print(f"failed: {failure}")
    print(f"wall s: {r.wall:.0f}")
    ok = r.ended.get("success", 0) == args.envs * args.episodes
    ok &= longest <= STILL_STEPS or not args.vary
    ok &= all(h < released for h in r.held_rad)
    within = used is None or used.within
    print("ok" if ok and within else "FAIL", flush=True)
    return ok and within


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", choices=list(KINDS), default="rack")
    parser.add_argument("--faces", choices=list(NUM_TILES), default="red")
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--physics", choices=PHYSICS, default="newton_mjwarp")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--start-offset-deg", type=float, default=0.0)
    parser.add_argument(
        "--target-radius",
        type=float,
        default=None,
        help="lay targets out to this far from the pan axis [m], short of the spec's",
    )
    parser.add_argument(
        "--detour",
        action="store_true",
        help="approach the hovers off them at times, as the tray policy's",
    )
    parser.add_argument(
        "--vary",
        action="store_true",
        help="draw the pick's hover, speed and jaw gap and blend the moves",
    )
    parser.add_argument(
        "--start-still",
        action="store_true",
        help=f"hold the start pose {START_STILL_STEPS} steps first",
    )
    args = parser.parse_args()
    # Inside the session: under PhysX, Kit ends the process as it closes.
    with session(args.physics, args.device, cameras=False):
        r = run(args)
        ok = report(r, args)
        fail_inside(ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
