"""Acceptance: lay each number of tiles out and let the arm rest through a
whole episode, on Newton MuJoCo-Warp on the CPU.

Runs in Isaac Lab's environment:

    python -m env.mahjong.tools.smoke --num-tiles 1 2 17 --envs 1 --seed 0

The arm holds its rest pose and touches nothing, so nothing but time_out
should end an episode: a tile moving as far as a push is the simulation
drifting. The cameras are left out; they render, and do not move anything.
Prints, per number of tiles, how each environment's episode ended, the
largest corner shift, and the most constraint rows and contacts an
environment needed against njmax and nconmax. Exits with 1 if an episode
ended otherwise or a buffer would have overflowed.
"""

import argparse
import sys
import time
from dataclasses import dataclass

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import matrix_from_quat
from isaaclab_newton.physics.newton_manager import NewtonManager
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import env.mahjong.tasks  # noqa: F401
from env.mahjong.layout import read_layout
from env.mahjong.scene_cfg import PhysicsCfg
from env.mahjong.tasks.reach.config.so101 import task_id
from env.mahjong.tasks.reach.spec import MAX_TILES
from env.mahjong.tasks.reach.success import face_corners

OUTCOMES = ("success", "pushed", "wrong_tile", "time_out")


@dataclass
class Result:
    num_tiles: int
    ended: list[str]
    shift_mm: float
    constraints: int
    contacts: float
    seconds: float

    @property
    def ok(self) -> bool:
        solver = PhysicsCfg().newton_mjwarp.solver_cfg
        return (
            all(e == "time_out" for e in self.ended)
            and self.constraints <= solver.njmax
            and self.contacts <= solver.nconmax
        )


def make_env(num_tiles: int, num_envs: int, seed: int) -> ManagerBasedRLEnv:
    cfg = load_cfg_from_registry(task_id(num_tiles), "env_cfg_entry_point")
    cfg = resolve_presets(cfg, ("newton_mjwarp",))
    cfg.scene.num_envs = num_envs
    cfg.sim.device = "cpu"
    cfg.seed = seed
    cfg.scene.side_cam = None
    cfg.scene.gripper_cam = None
    cfg.observations.images = None
    return ManagerBasedRLEnv(cfg)


def shift(env: ManagerBasedRLEnv) -> torch.Tensor:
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


def run(num_tiles: int, num_envs: int, seed: int) -> Result:
    env = make_env(num_tiles, num_envs, seed)
    start = time.time()
    env.reset()
    hold = env.scene["robot"].data.default_joint_pos.torch.clone()
    data = NewtonManager._solver.mjw_data
    ended: list[str | None] = [None] * num_envs
    largest = torch.zeros(num_envs)
    constraints, contacts = 0, 0.0
    while None in ended:
        _, _, terminated, truncated, _ = env.step(hold)
        done = (terminated | truncated).cpu()
        running = torch.tensor([e is None for e in ended]) & ~done
        largest = torch.where(
            running, torch.maximum(largest, shift(env).cpu()), largest
        )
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
    args = parser.parse_args()
    solver = PhysicsCfg().newton_mjwarp.solver_cfg
    print(f"njmax {solver.njmax}, nconmax {solver.nconmax}")
    print("tiles  ended                  shift mm  constraints  contacts  wall s")
    results = []
    for n in args.num_tiles:
        r = run(n, args.envs, args.seed)
        results.append(r)
        print(
            f"{r.num_tiles:5d}  {','.join(r.ended):21s}  {r.shift_mm:8.3f}"
            f"  {r.constraints:11d}  {r.contacts:8.1f}  {r.seconds:6.0f}"
            f"  {'ok' if r.ok else 'FAIL'}",
            flush=True,
        )
    sys.exit(0 if all(r.ok for r in results) else 1)


if __name__ == "__main__":
    main()
