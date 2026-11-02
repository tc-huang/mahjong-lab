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

"""Acceptance of the stand task's scripted policy: run it and count how its
episodes end, and how each standing tile stood.

Runs in Isaac Lab's environment:

    python -m mahjong_lab.scripts.run_stand --envs 4 --episodes 2
    python -m mahjong_lab.scripts.run_stand --physics isaacsim_physx --device cuda:0

The cameras are left out, as the policy reads the env's state, not images.
Prints how the episodes ended and how long the successful ones took; how
each successful tile stood, a step before its episode ended: its tilt, its
face's turn from the pan axis, its center's offset from the spot and its
height against standing on its end; the longest each episode holds its
goals still, and in which part; and the solver's peak use against njmax
and nconmax, which only MuJoCo-Warp has. Exits with 1 if an episode did not
succeed, held still longer than LIMIT_STEPS or a buffer would have
overflowed.

--trace-out writes every episode's steps to an .npz: the target's stance,
center and quaternion, the joints and the goals sent (TRACE_COLUMNS), each
step's part of the policy and how the episode ended; to see where a tile
falls over and what the arm was doing then.

--detour approaches the first pick off its hover at times and comes back
through it, --vary draws the first pick's grasp, hover and speed and never
stops between moves, and --start-still-steps holds the arm still that long
before the first move, as record.py --task stand's --detour, --vary and
--skip-frames do (scripted.stand_policy).

Still is mahjong_lab.holds', by which src/data/hover_dwell.py checks a
recorded dataset: no goal, the gripper's included, changes by STILL_DEG
between two steps, in degrees as the dataset's actions are; the start's
hold and the run that reaches the episode's end, where the stood tile
waits out its dwell, are left out.
"""

import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
from mahjong_lab.tasks.stand.config.so101 import TASKS, task_id
from mahjong_lab.tasks.stand.spec import stand_spec


@dataclass
class Result:
    ended: Counter = field(default_factory=Counter)
    seconds: list[float] = field(default_factory=list)
    """How long each successful episode took [s]."""
    stood: list[np.ndarray] = field(default_factory=list)
    """Each successful tile's tilt [deg], face turn [deg], offset [m] and
    height against standing [m]."""
    failures: list[str] = field(default_factory=list)
    """What each failed episode was doing as it ended."""
    stills: list[tuple[int, str]] = field(default_factory=list)
    """Each episode's longest hold [steps] and the part it began in."""
    solver: SolverUse | None = None
    wall: float = 0.0
    traces: dict[str, np.ndarray] = field(default_factory=dict)
    """With trace, each episode's steps as TRACE_COLUMNS, keyed
    e<env>_k<episode>, and its parts, keyed e<env>_k<episode>_parts."""


def stance(env, layout, spot: np.ndarray) -> np.ndarray:
    """Each environment's target's tilt [deg], face turn from the pan axis
    [deg], offset from the spot [m] and height against standing on its end
    [m], (envs, 4)."""
    from isaaclab.utils.math import matrix_from_quat

    from mahjong_lab.tasks.common.mdp.events import episode_term

    tiles = env.scene["tiles"].data
    body = episode_term(env).on_pad[:, 0]
    rows = np.arange(env.num_envs)
    pos = (
        (tiles.body_link_pos_w.torch[rows, body] - env.scene.env_origins).cpu().numpy()
    )
    rot = matrix_from_quat(tiles.body_link_quat_w.torch[rows, body]).cpu().numpy()
    tilt = np.degrees(np.arccos(np.clip(rot[:, 2, 1], -1.0, 1.0)))
    face = rot[:, :2, 2]
    to_arm = np.array(layout.pan_axis_xy) - pos[:, :2]
    cross = face[:, 0] * to_arm[:, 1] - face[:, 1] * to_arm[:, 0]
    turn = np.degrees(np.arctan2(cross, (face * to_arm).sum(axis=1)))
    offset = np.linalg.norm(pos[:, :2] - spot, axis=1)
    height = pos[:, 2] - layout.table_top_z - layout.tile_size[1] / 2
    return np.column_stack([tilt, turn, offset, height])


TRACE_COLUMNS = (
    "tilt_deg", "turn_deg", "offset_m", "height_m",
    "tile_x", "tile_y", "tile_z", "tile_qw", "tile_qx", "tile_qy", "tile_qz",
    *(f"q_{j}" for j in ("shoulder_pan", "shoulder_lift", "elbow_flex",
                         "wrist_flex", "wrist_roll", "gripper")),
    *(f"goal_{j}" for j in ("shoulder_pan", "shoulder_lift", "elbow_flex",
                            "wrist_flex", "wrist_roll", "gripper")),
)  # fmt: skip
"""A trace's columns: stance's, the target's center [m] in the scene's
frame and its quaternion (w, x, y, z) as Isaac Lab gives it, the arm's
joints [rad] before the step, and the goals the step sent [rad]."""


def pose(env, joints) -> np.ndarray:
    """Each environment's target's center and quaternion, and the joints
    in SO101_JOINTS' order, (envs, 13)."""
    from mahjong_lab.tasks.common.mdp.events import episode_term

    tiles = env.scene["tiles"].data
    body = episode_term(env).on_pad[:, 0]
    rows = np.arange(env.num_envs)
    pos = tiles.body_link_pos_w.torch[rows, body] - env.scene.env_origins
    quat = tiles.body_link_quat_w.torch[rows, body]
    q = env.scene["robot"].data.joint_pos.torch[:, joints.joint_ids]
    return np.concatenate([pos.cpu().numpy(), quat.cpu().numpy(), q.cpu().numpy()], 1)


def longest_still(goals: np.ndarray, skip: int = 0) -> tuple[int, int]:
    """Of an episode's goals, (steps, joints) [rad], from step skip on: the
    most steps in a row over which no goal changes, but for the run that
    reaches the end, and the step it starts at, as holds.longest_hold
    judges a dataset's actions; (0, skip) for none."""
    longest, at = longest_hold(np.degrees(goals[skip:]))
    return longest, skip + at


def run(
    envs: int,
    episodes: int,
    seed: int,
    physics: str,
    device: str,
    num_tiles: int,
    faces: str | None,
    start_offset_deg: float,
    target_radius: float | None = None,
    detour: bool = False,
    vary: bool = False,
    start_still_steps: int = 0,
    trace: bool = False,
) -> Result:
    # The policy's Newton imports pxr, which must wait for the session's Kit.
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg

    from mahjong_lab.assets import SO101_JOINTS
    from mahjong_lab.scripted.bridge import episodes_ended
    from mahjong_lab.scripted.grasp import VARY_SPREAD_M
    from mahjong_lab.scripted.stand_bridge import StandExpert

    layout = read_layout()
    spec = stand_spec(num_tiles, faces)
    spot = np.array(layout.pan_axis_xy) + np.array(spec.spot_from_pan_m)
    cfg = task_cfg(
        task_id(num_tiles, faces),
        num_envs=envs,
        physics=physics,
        device=device,
        seed=seed,
        cameras=False,
        start_offset_deg=start_offset_deg,
        grasp_spread_m=VARY_SPREAD_M if vary else 0.0,
    )
    cfg.target_radius_m = target_radius
    env = ManagerBasedRLEnv(cfg)
    result = Result()
    start = time.time()
    try:
        expert = StandExpert(env, layout, detour, vary, start_still_steps)
        policy = expert.policy
        solver = result.solver = SolverUse(env, physics)
        left = np.full(envs, episodes)
        steps = np.zeros(envs, dtype=int)
        joints = SceneEntityCfg(
            "robot", joint_names=list(SO101_JOINTS), preserve_order=True
        )
        joints.resolve(env.scene)
        before = stance(env, layout, spot)
        posed = pose(env, joints) if trace else None
        phases = [policy.phase(e) for e in range(envs)]
        sent: list[list[np.ndarray]] = [[] for _ in range(envs)]
        parts: list[list[str]] = [[] for _ in range(envs)]
        rows: list[list[np.ndarray]] = [[] for _ in range(envs)]
        env.reset()
        started_env_ids = list(range(envs))
        while left.any():
            expert.reset(started_env_ids)
            action = expert.pushed(expert.select_action())
            _, _, terminated, truncated, _ = env.step(action)
            goals = action.cpu().numpy()
            solver.update()
            steps += 1
            for e in range(envs):
                sent[e].append(goals[e])
                parts[e].append(phases[e])
                if posed is not None:
                    rows[e].append(np.concatenate([before[e], posed[e], goals[e]]))
            ended = episodes_ended(terminated, truncated)
            for e in ended:
                if left[e]:
                    held, at = longest_still(np.array(sent[e]), start_still_steps)
                    result.stills.append((held, parts[e][at]))
                    how = outcome(env, e)
                    result.ended[how] += 1
                    if how == "success":
                        result.seconds.append(steps[e] / CONTROL_HZ)
                        result.stood.append(before[e])
                    else:
                        why = policy.failures[e]
                        tilt, turn, off, height = before[e]
                        result.failures.append(
                            f"env {e} episode {episodes - left[e]}: {how} at step "
                            f"{steps[e]}, {phases[e]}"
                            + (f" ({why})" if why else "")
                            + f"; tile tilt {tilt:.1f} deg, face turn {turn:+.1f} deg, "
                            f"{off * 1000:.1f} mm off, height {height * 1000:+.1f} mm"
                        )
                    if trace:
                        key = f"e{e}_k{episodes - left[e]}"
                        result.traces[key] = np.array(rows[e], dtype=np.float32)
                        result.traces[f"{key}_parts"] = np.array(parts[e])
                        result.traces[f"{key}_outcome"] = np.array(how)
                    left[e] -= 1
                steps[e] = 0
                sent[e], parts[e], rows[e] = [], [], []
            before = stance(env, layout, spot)
            if trace:
                posed = pose(env, joints)
            phases = [policy.phase(e) for e in range(envs)]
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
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
        "--faces",
        choices=[f for _, f in TASKS],
        default=TASKS[0][1],
        help="the face set, which picks the stand task",
    )
    parser.add_argument(
        "--detour",
        action="store_true",
        help="approach the first pick off its hover at times, back through it",
    )
    parser.add_argument(
        "--vary",
        action="store_true",
        help="draw the first pick's grasp, hover and speed; never stop between moves",
    )
    parser.add_argument(
        "--start-still-steps",
        type=int,
        default=0,
        help="hold the arm still this many steps before the first move",
    )
    parser.add_argument(
        "--trace-out",
        type=Path,
        default=None,
        help="write every episode's steps (TRACE_COLUMNS), parts and outcome "
        "to this .npz",
    )
    args = parser.parse_args()
    (num_tiles,) = [n for n, f in TASKS if f == args.faces]
    # Inside the session: under PhysX, Kit ends the process as it closes.
    with session(args.physics, args.device, cameras=False):
        r = run(
            args.envs,
            args.episodes,
            args.seed,
            args.physics,
            args.device,
            num_tiles,
            args.faces,
            args.start_offset_deg,
            args.target_radius,
            args.detour,
            args.vary,
            args.start_still_steps,
            trace=args.trace_out is not None,
        )
        if args.trace_out is not None:
            arrays: dict[str, Any] = {"columns": np.array(TRACE_COLUMNS), **r.traces}
            np.savez_compressed(args.trace_out, **arrays)
            print(f"traces: {args.trace_out}", flush=True)
        ok = report(r, args, num_tiles)
        fail_inside(ok)
    sys.exit(0 if ok else 1)


def report(r: Result, args, num_tiles: int) -> bool:
    """Prints r; whether the run passed."""
    print(f"{task_id(num_tiles, args.faces)}, {args.physics} on {args.device}")
    print("ended:", ", ".join(f"{k} {v}" for k, v in sorted(r.ended.items())))
    print(f"success s: {spread(r.seconds)}")
    stood = np.array(r.stood) if r.stood else np.zeros((0, 4))
    print(f"tilt deg: {spread(stood[:, 0])}")
    print(f"face turn deg: {spread(stood[:, 1])}")
    print(f"offset mm: {spread(stood[:, 2], 1000)}")
    print(f"height mm: {spread(stood[:, 3], 1000, 2)}")
    held = [h for h, _ in r.stills]
    if held:
        longest = max(r.stills)
        where = Counter(part for h, part in r.stills if h == longest[0])
        print(
            f"longest still steps: median {np.median(held):.0f}, max {longest[0]}"
            f" (in {', '.join(f'{p} {n}' for p, n in sorted(where.items()))})"
        )
    still = all(h <= LIMIT_STEPS for h in held)
    if not still:
        print(f"held still longer than {LIMIT_STEPS} steps")
    used = r.solver
    if used is not None and used.constraints is not None:
        print(f"peak constraints {used.constraints}, contacts {used.contacts:.1f}")
    for failure in r.failures:
        print(f"failed: {failure}")
    print(f"wall s: {r.wall:.0f}")
    ok = r.ended.get("success", 0) == args.envs * args.episodes
    within = used is None or used.within
    print("ok" if ok and within and still else "FAIL", flush=True)
    return ok and within and still


if __name__ == "__main__":
    main()
