"""Acceptance of the scripted policy: run it over each number of tiles and
count how its episodes end.

Runs in Isaac Lab's environment:

    python -m env.mahjong.tools.run_scripted --envs 4 --episodes 2
    python -m env.mahjong.tools.run_scripted --physics isaacsim_physx --device cuda:0

Each environment runs --episodes episodes; its seeds follow from --seed as
every reach episode's do. The cameras are left out, as the policy reads the
env's state, not images. --faces, --start-offset-deg and --perturb vary
the episodes as record.py's do, to try them before recording. Prints, per
number of tiles, how the episodes ended, how long the successful ones
took, the waypoint and hover heights drawn, how far the tip held from its
planned hover, in height and across, the least height of the arm's lowest
collider above the target's face, and the solver's peak use against njmax
and nconmax, which only MuJoCo-Warp has. Exits with 1 if an episode did not
succeed or a buffer would have overflowed.
"""

import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from env.mahjong.layout import read_layout
from env.mahjong.tasks.reach.spec import CONTROL_HZ, FACE_SETS, MAX_TILES
from env.mahjong.tools.runtime import (
    PHYSICS,
    SolverUse,
    fail_inside,
    make_env,
    outcome,
    session,
)


@dataclass
class Result:
    num_tiles: int
    ended: Counter = field(default_factory=Counter)
    seconds: list[float] = field(default_factory=list)
    """How long each successful episode took [s]."""
    waypoints: list[float] = field(default_factory=list)
    hovers: list[float] = field(default_factory=list)
    errors: list[np.ndarray] = field(default_factory=list)
    """Each success's tip against its planned hover, held still, (3,) [m]."""
    clearances: list[float] = field(default_factory=list)
    """Each success's least height of the arm's lowest collider above the
    target's face [m]."""
    solver: SolverUse | None = None
    wall: float = 0.0

    @property
    def ok(self) -> bool:
        within = self.solver is None or self.solver.within
        return set(self.ended) == {"success"} and within


def run(
    num_tiles: int,
    envs: int,
    episodes: int,
    seed: int,
    physics: str,
    device: str,
    faces: str | None = None,
    start_offset_deg: float = 0.0,
    perturb: bool = False,
) -> Result:
    # The policy's Newton imports pxr, which must wait for the session's Kit.
    from env.mahjong.scripted.bridge import clearances, make_policy, tip_errors
    from env.mahjong.scripted.rollout import rollout

    layout = read_layout()
    env = make_env(
        num_tiles,
        num_envs=envs,
        physics=physics,
        device=device,
        seed=seed,
        cameras=False,
        faces=faces,
        start_offset_deg=start_offset_deg,
    )
    result = Result(num_tiles)
    start = time.time()
    try:
        policy = make_policy(env, layout, perturb)
        solver = result.solver = SolverUse(env, physics)
        left = np.full(envs, episodes)
        steps = np.zeros(envs, dtype=int)
        last = np.zeros((envs, 3))
        least = np.full(envs, np.inf)
        for step in rollout(env, layout, policy):
            for e in step.planned:
                plan = policy.plans[e]
                if left[e] and plan is not None:
                    result.waypoints.append(plan.waypoint_height)
                    result.hovers.append(plan.hover_height)
            solver.update()
            steps += 1
            running = tip_errors(env, layout, policy)
            clearance = clearances(env, policy)
            for e in step.ended:
                if left[e]:
                    ended = outcome(env, e)
                    result.ended[ended] += 1
                    if ended == "success":
                        result.seconds.append(steps[e] / CONTROL_HZ)
                        result.errors.append(last[e].copy())
                        result.clearances.append(float(least[e]))
                    left[e] -= 1
                steps[e] = 0
                least[e] = np.inf
            last = running
            least = np.minimum(least, clearance)
            if not left.any():
                break
    finally:
        env.close()
    result.wall = time.time() - start
    return result


def spread(values: list[float], scale: float) -> str:
    if not values:
        return "-"
    return f"{min(values) * scale:.1f} to {max(values) * scale:.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--num-tiles", type=int, nargs="+", default=list(range(1, MAX_TILES + 1))
    )
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--physics", choices=PHYSICS, default="newton_mjwarp")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--faces", choices=FACE_SETS, default=None)
    parser.add_argument("--start-offset-deg", type=float, default=0.0)
    parser.add_argument("--perturb", action="store_true")
    args = parser.parse_args()
    print(f"{args.physics} on {args.device}")
    print(
        "tiles  ended                          success s  waypoint cm  hover mm"
        "  tip z mm       across mm  clear mm  constraints  contacts  wall s"
    )
    results = []
    with session(args.physics, args.device, cameras=False):
        for n in args.num_tiles:
            r = run(
                n,
                args.envs,
                args.episodes,
                args.seed,
                args.physics,
                args.device,
                args.faces,
                args.start_offset_deg,
                args.perturb,
            )
            results.append(r)
            ended = ",".join(f"{k} {v}" for k, v in sorted(r.ended.items()))
            used = (
                "           -         -"
                if r.solver is None or r.solver.constraints is None
                else f"  {r.solver.constraints:11d}  {r.solver.contacts:8.1f}"
            )
            print(
                f"{n:5d}  {ended:29s}  {spread(r.seconds, 1):>9s}"
                f"  {spread(r.waypoints, 100):>11s}  {spread(r.hovers, 1000):>8s}"
                f"  {spread([e[2] for e in r.errors], 1000):>13s}"
                f"  {spread([float(np.hypot(*e[:2])) for e in r.errors], 1000):>11s}"
                f"  {spread(r.clearances, 1000):>8s}"
                f"{used}  {r.wall:6.0f}  {'ok' if r.ok else 'FAIL'}",
                flush=True,
            )
        fail_inside(all(r.ok for r in results))
    sys.exit(0 if all(r.ok for r in results) else 1)


if __name__ == "__main__":
    main()
