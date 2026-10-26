"""Acceptance of the stand task's scripted policy: run it and count how its
episodes end, and how each standing tile stood.

Runs in Isaac Lab's environment:

    python -m mahjong_lab.tools.run_stand --envs 4 --episodes 2
    python -m mahjong_lab.tools.run_stand --physics isaacsim_physx --device cuda:0

The cameras are left out, as the policy reads the env's state, not images.
Prints how the episodes ended and how long the successful ones took; how
each successful tile stood, a step before its episode ended: its tilt, its
face's turn from the pan axis, its center's offset from the spot and its
height against standing on its end; and the solver's peak use against
njmax and nconmax, which only MuJoCo-Warp has. Exits with 1 if an episode
did not succeed or a buffer would have overflowed.
"""

import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch

from mahjong_lab.layout import read_layout
from mahjong_lab.runtime import PHYSICS, SolverUse, outcome, session, task_cfg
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
    solver: SolverUse | None = None
    wall: float = 0.0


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
) -> Result:
    # The policy's Newton imports pxr, which must wait for the session's Kit.
    from isaaclab.envs import ManagerBasedRLEnv

    from mahjong_lab.scripted.bridge import episodes_ended
    from mahjong_lab.scripted.stand_bridge import make_policy, plan, state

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
    )
    cfg.target_radius_m = target_radius
    env = ManagerBasedRLEnv(cfg)
    result = Result()
    start = time.time()
    try:
        policy = make_policy(env, layout)
        solver = result.solver = SolverUse(env, physics)
        left = np.full(envs, episodes)
        steps = np.zeros(envs, dtype=int)
        before = stance(env, layout, spot)
        phases = [policy.phase(e) for e in range(envs)]
        env.reset()
        started_env_ids = list(range(envs))
        while left.any():
            plan(env, layout, policy, started_env_ids)
            goals = policy.select_action(lambda e: state(env, layout, e))
            _, _, terminated, truncated, _ = env.step(
                torch.tensor(goals, dtype=torch.float32, device=env.device)
            )
            solver.update()
            steps += 1
            ended = episodes_ended(terminated, truncated)
            for e in ended:
                if left[e]:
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
                    left[e] -= 1
                steps[e] = 0
            before = stance(env, layout, spot)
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
        )
        ok = report(r, args, num_tiles)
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
    used = r.solver
    if used is not None and used.constraints is not None:
        print(f"peak constraints {used.constraints}, contacts {used.contacts:.1f}")
    for failure in r.failures:
        print(f"failed: {failure}")
    print(f"wall s: {r.wall:.0f}")
    ok = r.ended.get("success", 0) == args.envs * args.episodes
    within = used is None or used.within
    print("ok" if ok and within else "FAIL", flush=True)
    return ok and within


if __name__ == "__main__":
    main()
