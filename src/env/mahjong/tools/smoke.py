"""Acceptance: lay each number of tiles out and let the arm rest through a
whole episode, on either physics engine.

Runs in Isaac Lab's environment:

    python -m env.mahjong.tools.smoke --num-tiles 1 2 17 --envs 1 --seed 0
    python -m env.mahjong.tools.smoke --physics isaacsim_physx --device cuda:0

The arm holds its rest pose and touches nothing, so nothing but time_out
should end an episode: a tile moving as far as a push is the simulation
drifting. The cameras are left out; they render, and do not move anything.
Prints, per number of tiles, how each environment's episode ended, the
largest corner shift, and the most constraint rows and contacts an
environment needed against njmax and nconmax, which only MuJoCo-Warp has.
Exits with 1 if an episode ended otherwise or a buffer would have
overflowed.
"""

import argparse
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from isaaclab.utils.math import matrix_from_quat

from env.mahjong.layout import read_layout
from env.mahjong.scene_cfg import PhysicsCfg
from env.mahjong.tasks.reach.spec import MAX_TILES
from env.mahjong.tasks.reach.success import face_corners
from env.mahjong.tools.runtime import PHYSICS, make_env, session

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

OUTCOMES = ("success", "pushed", "wrong_tile", "time_out")


@dataclass
class Result:
    num_tiles: int
    ended: list[str]
    shift_mm: float
    constraints: int | None
    """MuJoCo-Warp's peak constraint rows; None on other engines."""
    contacts: float | None
    seconds: float

    @property
    def ok(self) -> bool:
        solver = PhysicsCfg().newton_mjwarp.solver_cfg
        return all(e == "time_out" for e in self.ended) and (
            self.constraints is None
            or self.contacts is None
            or (self.constraints <= solver.njmax and self.contacts <= solver.nconmax)
        )


def shift(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """Each environment's largest corner shift of a tile on the pad [m]."""
    episode = env.event_manager.get_term_cfg("lay_out").func
    data = env.scene["tiles"].data
    on_pad = episode.on_pad
    pos = torch.gather(
        data.body_link_pos_w.torch, 1, on_pad[..., None].expand(-1, -1, 3)
    )
    quat = torch.gather(
        data.body_link_quat_w.torch, 1, on_pad[..., None].expand(-1, -1, 4)
    )
    corners = face_corners(pos, matrix_from_quat(quat), read_layout().tile_size)
    return (corners - episode.laid_corners).norm(dim=-1).flatten(1).amax(dim=1)


def run(num_tiles: int, num_envs: int, seed: int, physics: str, device: str) -> Result:
    env = make_env(
        num_tiles,
        num_envs=num_envs,
        physics=physics,
        device=device,
        seed=seed,
        cameras=False,
    )
    start = time.time()
    env.reset()
    hold = env.scene["robot"].data.default_joint_pos.torch.clone()
    ended: list[str | None] = [None] * num_envs
    largest = torch.zeros(num_envs)
    constraints, contacts = None, None
    if physics == "newton_mjwarp":
        from isaaclab_newton.physics.newton_manager import NewtonManager

        data = NewtonManager._solver.mjw_data
        constraints, contacts = 0, 0.0
    while None in ended:
        _, _, terminated, truncated, _ = env.step(hold)
        done = (terminated | truncated).cpu()
        running = torch.tensor([e is None for e in ended]) & ~done
        largest = torch.where(
            running, torch.maximum(largest, shift(env).cpu()), largest
        )
        if constraints is not None and contacts is not None:
            constraints = max(constraints, int(data.nefc.numpy().max()))
            contacts = max(contacts, float(data.nacon.numpy()[0]) / num_envs)
        for e in done.nonzero().flatten().tolist():
            if ended[e] is None:
                ended[e] = next(
                    name
                    for name in OUTCOMES
                    if bool(env.termination_manager.get_term(name)[e])
                )
    seconds = time.time() - start
    env.close()
    return Result(
        num_tiles,
        [e for e in ended if e is not None],
        float(largest.max()) * 1000,
        constraints,
        contacts,
        seconds,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--num-tiles", type=int, nargs="+", default=list(range(1, MAX_TILES + 1))
    )
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--physics", choices=PHYSICS, default="newton_mjwarp")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    solver = PhysicsCfg().newton_mjwarp.solver_cfg
    print(f"{args.physics} on {args.device}")
    print(f"njmax {solver.njmax}, nconmax {solver.nconmax} (MuJoCo-Warp only)")
    print("tiles  ended                  shift mm  constraints  contacts  wall s")
    results = []
    with session(args.physics, args.device, cameras=False):
        for n in args.num_tiles:
            r = run(n, args.envs, args.seed, args.physics, args.device)
            results.append(r)
            used = (
                "           -         -"
                if r.constraints is None or r.contacts is None
                else f"  {r.constraints:10d}  {r.contacts:8.1f}"
            )
            print(
                f"{r.num_tiles:5d}  {','.join(r.ended):21s}  {r.shift_mm:8.3f}"
                f"{used}  {r.seconds:6.0f}  {'ok' if r.ok else 'FAIL'}",
                flush=True,
            )
    sys.exit(0 if all(r.ok for r in results) else 1)


if __name__ == "__main__":
    main()
