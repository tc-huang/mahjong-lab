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

"""Acceptance of the tray task's scripted policy: run it and count how its
episodes end, and how each tile sat in the hand once lifted.

Runs in Isaac Lab's environment:

    python -m mahjong_lab.scripts.run_tray --envs 4 --episodes 2
    python -m mahjong_lab.scripts.run_tray --physics isaacsim_physx --device cuda:0

The cameras are left out, as the policy reads the env's state, not images.
Prints how the episodes ended and how long the successful ones took; for
each lift, how far the tile rose and where it sat in the hand against the
planned grasp; and the solver's peak use against njmax and nconmax, which
only MuJoCo-Warp has. Exits with 1 if an episode did not succeed or a
buffer would have overflowed.

Under MuJoCo-Warp a tile the jaws touch while it rests in the pocket sinks
through it (scripts/mahjong/scene/tray.py), so there the place fails
whatever the policy does; so on newton_mjwarp the lifts alone are judged,
as --pick-only does: every tile picked up, risen and held within held_m of
the grasp point. --no-pick-only judges the place there too, to see it fail,
and --pick-only judges the lifts alone on another engine.

--perturb pushes the arm off its hovers and back, as record.py --perturb
does, to check that the pushed demonstrations still succeed; --detour
approaches the hovers off them at times and comes back through them, as
record.py --detour does; --vary, --arm-shift-mm, --arm-turn-deg,
--cam-shift-mm, --cam-turn-deg, --tray-shift-mm and --tray-turn-deg as
record.py's. With --vary, each grasp's
drawn distance of the tile from the fixed jaw and hover are printed too.
--start-still-steps holds the arm still that long before the first move, as
record.py's --skip-frames does.

With front_cam moving, the cameras render, and --frames-out saves each
environment's first episode's front_cam frame FRAME_STEP steps in, with
the move drawn, as an .npz to look at.
"""

import argparse
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from mahjong_lab.layout import read_layout
from mahjong_lab.runtime import (
    PHYSICS,
    SolverUse,
    fail_inside,
    outcome,
    session,
    task_cfg,
)
from mahjong_lab.scripts.variation_args import add_variation_args, variation
from mahjong_lab.tasks.common.spec import CONTROL_HZ
from mahjong_lab.tasks.tray.config.so101 import TASKS, task_id
from mahjong_lab.tasks.tray.spec import tray_spec
from mahjong_lab.tasks.tray.variation import STILL, TrayVariation

FRAME_STEP = 15
"""Of an episode, when --frames-out takes front_cam's frame: after the
reset's antialiasing has let go of the last episode's tiles."""


@dataclass
class Result:
    ended: Counter = field(default_factory=Counter)
    seconds: list[float] = field(default_factory=list)
    """How long each successful episode took [s]."""
    rises: list[float] = field(default_factory=list)
    """How far each lifted tile's center rose above where it was laid [m]."""
    in_hand: list[np.ndarray] = field(default_factory=list)
    """Each lifted tile's center in the gripper's frame against the planned
    grasp's, (3,) [m]."""
    tilts: list[float] = field(default_factory=list)
    """How far each grasp leaned its fingers from straight down [rad]."""
    grasp_x: list[float] = field(default_factory=list)
    """Each grasp's planned tile center along the gripper's x [m]."""
    hovers: list[float] = field(default_factory=list)
    """Each pick's hover, back along the fingers from the grasp [m]."""
    arm_shifts: list[np.ndarray] = field(default_factory=list)
    """Where each episode's arm base stood off layout.json's, (3,) [m]."""
    arm_yaws: list[float] = field(default_factory=list)
    """How far each episode's arm base was turned about the vertical [rad]."""
    cam_shifts: list[np.ndarray] = field(default_factory=list)
    """Where each episode's front_cam stood off the scene's, (3,) [m]."""
    cam_turns: list[np.ndarray] = field(default_factory=list)
    """How far each episode's front_cam was turned about its axes, (3,) [rad]."""
    tray_shifts: list[np.ndarray] = field(default_factory=list)
    """Where each episode's tray stood off layout.json's, (3,) [m]."""
    tray_yaws: list[float] = field(default_factory=list)
    """How far each episode's tray was turned about the vertical [rad]."""
    failures: list[str] = field(default_factory=list)
    """What each failed episode was doing as it ended."""
    solver: SolverUse | None = None
    wall: float = 0.0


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
    perturb: bool = False,
    detour: bool = False,
    vary: bool = False,
    start_still_steps: int = 0,
    frames_out: Path | None = None,
    variation: TrayVariation = STILL,
) -> Result:
    # The policy's Newton imports pxr, which must wait for the session's Kit.
    from isaaclab.envs import ManagerBasedRLEnv

    from mahjong_lab.scripted.bridge import episodes_ended
    from mahjong_lab.scripted.grasp import VARY_SPREAD_M
    from mahjong_lab.scripted.tray_bridge import (
        TrayExpert,
        front_cam_draws,
        in_hand,
        targets,
    )

    layout = read_layout()
    cfg = task_cfg(
        task_id(num_tiles, faces),
        num_envs=envs,
        physics=physics,
        device=device,
        seed=seed,
        cameras=variation.moves_front_cam,
        start_offset_deg=start_offset_deg,
        grasp_spread_m=VARY_SPREAD_M if vary else 0.0,
        variation=variation,
    )
    cfg.target_radius_m = target_radius
    env = ManagerBasedRLEnv(cfg)
    result = Result()
    start = time.time()
    try:
        expert = TrayExpert(env, layout, perturb, detour, vary, start_still_steps)
        policy = expert.policy
        solver = result.solver = SolverUse(env, physics)
        left = np.full(envs, episodes)
        steps = np.zeros(envs, dtype=int)
        laid = np.zeros((envs, 3))
        decoy_shift, decoy_local = decoy_state(env, layout)
        frames: dict[int, np.ndarray] = {}
        env.reset()
        started_env_ids = list(range(envs))
        while left.any():
            new_plans = expert.reset(started_env_ids)
            taken_action = expert.pushed(expert.select_action())
            _, _, terminated, truncated, _ = env.step(taken_action)
            if started_env_ids:
                laid[started_env_ids] = targets(env, layout, started_env_ids)[0]
                for e, pick in new_plans.items():
                    if left[e]:
                        result.tilts.append(pick.plan.grasp_tilt)
                        result.grasp_x.append(float(pick.plan.grasp_point[0]))
                        result.hovers.append(pick.plan.hover)
                        result.arm_shifts.append(pick.arm_shift)
                        turn = pick.arm_turn
                        result.arm_yaws.append(math.atan2(turn[1, 0], turn[0, 0]))
                        result.tray_shifts.append(pick.tray_shift)
                        result.tray_yaws.append(pick.tray_yaw)
                cam_shift, cam_turn = front_cam_draws(env, started_env_ids)
                for row, e in enumerate(started_env_ids):
                    if left[e]:
                        result.cam_shifts.append(cam_shift[row].numpy())
                        result.cam_turns.append(cam_turn[row].numpy())
            solver.update()
            steps += 1
            if frames_out is not None and "front_cam" in env.scene.sensors:
                rgb = env.scene["front_cam"].data.output["rgb"]
                for e in np.flatnonzero(steps == FRAME_STEP):
                    frames.setdefault(int(e), rgb[e, ..., :3].cpu().numpy())
            waiting = [
                e
                for e in range(envs)
                if left[e]
                and policy.plans[e] is not None
                and policy.steps[e] == len(policy.plans[e].pick.q)  # type: ignore[union-attr]
            ]
            if waiting:
                local, _ = in_hand(env, layout, waiting)
                centers = targets(env, layout, waiting)[0]
                for row, e in enumerate(waiting):
                    result.rises.append(float(centers[row, 2] - laid[e, 2]))
                    planned = policy.plans[e].grasp_point  # type: ignore[union-attr]
                    result.in_hand.append(local[row] - planned)
            ended = episodes_ended(terminated, truncated)
            for e in ended:
                if left[e]:
                    how = outcome(env, e)
                    result.ended[how] += 1
                    if how == "success":
                        result.seconds.append(steps[e] / CONTROL_HZ)
                    else:
                        failed = policy.plans[e]
                        phase = "-" if failed is None else failed.phase(steps[e] - 1)
                        result.failures.append(
                            f"env {e} episode {episodes - left[e]}: {how} at step "
                            f"{steps[e]}, {phase}"
                            + moved(how, decoy_shift[e], decoy_local[e])
                        )
                    left[e] -= 1
                steps[e] = 0
            decoy_shift, decoy_local = decoy_state(env, layout)
            started_env_ids = ended
        if frames_out is not None and frames:
            ids = sorted(frames)
            np.savez_compressed(
                frames_out,
                front_cam=np.stack([frames[e] for e in ids]),
                env=np.array(ids),
                cam_shift=front_cam_draws(env, ids)[0].numpy(),
            )
    finally:
        env.close()
    result.wall = time.time() - start
    return result


def decoy_state(env, layout):
    """Each environment's decoys' farthest corner shift from where they were
    laid, (envs, decoys) [m], and their centers in the target's frame,
    (envs, decoys, 2), the target as it is now."""
    from isaaclab.utils.math import matrix_from_quat

    from mahjong_lab.tasks.common.mdp.events import episode_term
    from mahjong_lab.tasks.common.success import face_corners

    lay_out = episode_term(env)
    tiles = env.scene["tiles"].data
    on_pad = lay_out.on_pad
    pos = torch.gather(
        tiles.body_link_pos_w.torch, 1, on_pad[..., None].expand(-1, -1, 3)
    )
    quat = torch.gather(
        tiles.body_link_quat_w.torch, 1, on_pad[..., None].expand(-1, -1, 4)
    )
    rot = matrix_from_quat(quat)
    corners = face_corners(pos, rot, layout.tile_size)
    shift = (corners - lay_out.laid_corners).norm(dim=-1).amax(dim=-1)[:, 1:]
    local = torch.einsum("eji,edj->edi", rot[:, 0], pos[:, 1:] - pos[:, :1])[..., :2]
    return shift.cpu().numpy(), local.cpu().numpy()


def moved(ended: str, shift: np.ndarray, local: np.ndarray) -> str:
    """For a push, the decoy that had moved most a step before, how far,
    and where it lay in the target's frame."""
    if ended != "pushed" or not len(shift):
        return ""
    d = int(shift.argmax())
    x, y = local[d] * 1000
    return f", decoy {d + 1} moved {shift[d] * 1000:.2f} mm, at ({x:.1f}, {y:.1f}) mm in the target's frame"


def spread(values, scale: float) -> str:
    values = list(values)
    if not values:
        return "-"
    return f"{min(values) * scale:.1f} to {max(values) * scale:.1f}"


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
        "--pick-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="judge the lifts alone; by default so on newton_mjwarp, where the"
        " place cannot succeed, and not on another engine",
    )
    parser.add_argument(
        "--perturb", action="store_true", help="push the arm off its hovers and back"
    )
    parser.add_argument(
        "--detour",
        action="store_true",
        help="approach the hovers off them at times and come back through them",
    )
    parser.add_argument(
        "--target-radius",
        type=float,
        default=None,
        help="lay targets out to this far from the pan axis [m], short of grasp.json's",
    )
    parser.add_argument(
        "--faces",
        choices=[f for _, f in TASKS],
        default=TASKS[0][1],
        help="the face set, which picks the tray task",
    )
    parser.add_argument(
        "--vary",
        action="store_true",
        help="draw each pick's grasp, hover and speed; never stop between moves",
    )
    add_variation_args(parser)
    parser.add_argument(
        "--frames-out",
        type=Path,
        default=None,
        help="with front_cam moving: save a front_cam frame per environment",
    )
    parser.add_argument(
        "--start-still-steps",
        type=int,
        default=0,
        help="hold the arm still this many steps before the first move",
    )
    args = parser.parse_args()
    if args.pick_only is None:
        args.pick_only = args.physics == "newton_mjwarp"
    if args.perturb and args.detour:
        parser.error("--perturb and --detour are either-or")
    if args.perturb and args.vary:
        parser.error("--perturb and --vary are either-or")
    faces = args.faces
    (num_tiles,) = [n for n, f in TASKS if f == faces]
    spec = tray_spec(num_tiles, faces)
    moves = variation(args)
    # Inside the session: under PhysX, Kit ends the process as it closes.
    with session(args.physics, args.device, cameras=moves.moves_front_cam):
        r = run(
            args.envs,
            args.episodes,
            args.seed,
            args.physics,
            args.device,
            num_tiles,
            faces,
            args.start_offset_deg,
            args.target_radius,
            args.perturb,
            args.detour,
            args.vary,
            args.start_still_steps,
            args.frames_out,
            moves,
        )
        ok = report(r, args, spec, num_tiles, faces)
        fail_inside(ok)
    sys.exit(0 if ok else 1)


def report(r: Result, args, spec, num_tiles: int, faces: str | None) -> bool:
    """Prints r; whether the run passed."""
    print(f"{task_id(num_tiles, faces)}, {args.physics} on {args.device}")
    print("ended:", ", ".join(f"{k} {v}" for k, v in sorted(r.ended.items())))
    print(f"success s: {spread(r.seconds, 1)}")
    print(f"lifts: {len(r.rises)}, rose mm: {spread(r.rises, 1000)}")
    leans = np.degrees(r.tilts).round().astype(int) if r.tilts else np.zeros(0, int)
    counts = ", ".join(
        f"{t} deg {n}" for t, n in zip(*np.unique(leans, return_counts=True))
    )
    print(f"grasps by lean: {counts or '-'}")
    if r.grasp_x:
        print(f"planned grasp x mm: {spread(r.grasp_x, 1000)}")
        print(f"hover mm: {spread(r.hovers, 1000)}")
    if r.arm_shifts:
        shifts = np.array(r.arm_shifts)
        for axis, name in enumerate("xyz"):
            print(f"arm base {name} mm: {spread(shifts[:, axis], 1000)}")
        print(f"arm base yaw deg: {spread(np.degrees(r.arm_yaws), 1)}")
    if r.tray_shifts and np.abs(r.tray_shifts).max() + np.abs(r.tray_yaws).max() > 0:
        shifts = np.array(r.tray_shifts)
        for axis, name in enumerate("xy"):
            print(f"tray {name} mm: {spread(shifts[:, axis], 1000)}")
        print(f"tray yaw deg: {spread(np.degrees(r.tray_yaws), 1)}")
    if r.cam_shifts and np.abs(r.cam_shifts).max() + np.abs(r.cam_turns).max() > 0:
        shifts, turns = np.array(r.cam_shifts), np.degrees(r.cam_turns)
        for axis, name in enumerate("xyz"):
            print(f"front_cam {name} mm: {spread(shifts[:, axis], 1000)}")
        for axis, name in enumerate(("roll", "pitch", "yaw")):
            print(f"front_cam {name} deg: {spread(turns[:, axis], 1)}")
    offsets = np.array(r.in_hand) if r.in_hand else np.zeros((0, 3))
    for axis, name in enumerate("xyz"):
        print(f"in hand {name} vs planned mm: {spread(offsets[:, axis], 1000)}")
    used = r.solver
    if used is not None and used.constraints is not None:
        print(f"peak constraints {used.constraints}, contacts {used.contacts:.1f}")
    for failure in r.failures:
        print(f"failed: {failure}")
    print(f"wall s: {r.wall:.0f}")
    if args.pick_only:
        print("judged: the lifts alone, not the place (--pick-only)")
    total = args.envs * args.episodes
    # The tile slides in the jaws under MuJoCo-Warp, more with --vary's grasps,
    # so --pick-only holds it to held_m, not the tighter in_hand_m.
    reach = spec.held_m if args.pick_only else spec.in_hand_m
    held = all(np.linalg.norm(o) <= reach for o in r.in_hand)
    picked = len(r.rises) == total and held and min(r.rises) >= spec.lift_m
    within = used is None or used.within
    ok = picked if args.pick_only else r.ended.get("success", 0) == total
    print("ok" if ok and within else "FAIL", flush=True)
    return ok and within


if __name__ == "__main__":
    main()
