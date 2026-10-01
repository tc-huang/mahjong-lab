"""Load a mahjong task, hold the arm where it starts and let the tiles settle.

Checks that the scene came up as the Newton examples expect: the arm keeps
its pose under gravity and every tile rests on the pad. The arm's goals are
offset by the Newton examples' ServoFeedforward, as their policies send them:
the STS3215 servos hold short of a goal by the load over kp. Takes Isaac Lab's
launcher arguments (--device, --viz) and presets (physics=...), e.g.

    python -m env.lightbox.isaaclab.smoke --task Mahjong-L6-RackTwo-SO101-v0 \
        --num_envs 4 --device cpu --viz none physics=newton_mjwarp

--hold keeps stepping after the checks, for watching in a visualizer.
"""

import argparse
import contextlib
import io
import sys
import time
from typing import TYPE_CHECKING, cast

import gymnasium as gym
import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.common import apply_env_overrides
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import env.lightbox.isaaclab  # noqa: F401  (registers the tasks)
from env.lightbox.isaaclab.env_cfg import JOINTS, view_env0_in_kit

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def as_torch(value):
    """Asset data is a ProxyArray in Isaac Lab 3.0."""
    return value.torch if hasattr(value, "torch") else value


def main():
    # --hold never returns; print as it goes, also to a pipe or `docker logs`.
    cast(io.TextIOWrapper, sys.stdout).reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Mahjong-L6-RackTwo-SO101-v0")
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--hold", action="store_true")
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    add_launcher_args(parser)
    parser.set_defaults(device=None, visualizer=["none"])
    args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
    sys.argv = [sys.argv[0]] + hydra_args

    env_cfg, _ = resolve_task_config(args.task, "")
    apply_env_overrides(args, env_cfg)
    if "kit" in (args.visualizer or []):
        view_env0_in_kit(env_cfg)
    # The Kit launcher needs a device; take the one the config resolved.
    args.device = env_cfg.sim.device
    with (
        launch_simulation(env_cfg, args),
        contextlib.closing(
            cast("ManagerBasedRLEnv", gym.make(args.task, cfg=env_cfg))
        ) as env,
    ):
        env.reset()
        scene = env.unwrapped.scene
        robot = scene["robot"]
        joints, _ = robot.find_joints(list(JOINTS), preserve_order=True)
        hold = as_torch(robot.data.joint_pos)[:, joints].clone()
        from env.lightbox.newton.scene import ServoFeedforward, Sim, open_scene

        feedforward = ServoFeedforward(Sim(open_scene()).solver.mj_model)
        q = hold.cpu().numpy().astype(float)
        goals = torch.tensor(
            np.stack([feedforward(row, 0.0 * row) for row in q]),
            dtype=hold.dtype,
            device=hold.device,
        )
        # InteractiveScene has no __iter__; iterating it indexes 0, 1, ...
        tiles = [name for name in scene.keys() if name.startswith("tile_")]  # noqa: SIM118
        arm_start = as_torch(robot.data.body_pos_w).clone()
        tile_start = {t: as_torch(scene[t].data.root_pos_w).clone() for t in tiles}

        steps = round(args.seconds / env.unwrapped.step_dt)
        start = time.monotonic()
        for _ in range(steps):
            with torch.inference_mode():
                env.step(goals)
        wall = time.monotonic() - start

        arm_drift = (as_torch(robot.data.body_pos_w) - arm_start).norm(dim=-1)
        print(
            f"[smoke] {args.task}: {env.unwrapped.num_envs} envs, {steps} steps "
            f"in {wall:.1f} s ({wall / steps * 1000:.0f} ms per step)"
        )
        per_body = ", ".join(
            f"{name} {drift * 1000:.1f}"
            for name, drift in zip(
                robot.body_names, arm_drift.max(dim=0).values.tolist()
            )
        )
        print(
            f"[smoke] arm drift max {arm_drift.max().item() * 1000:.2f} mm ({per_body})"
        )
        error = as_torch(robot.data.joint_pos)[:, joints] - hold
        for field in (
            "default_mass",
            "joint_stiffness",
            "joint_damping",
            "joint_effort_limits",
        ):
            value = getattr(robot.data, field, None)
            if value is not None:
                value = as_torch(value)[0]
                if field != "default_mass":
                    value = value[joints]
                print(f"[smoke] {field}: {[round(v, 4) for v in value.tolist()]}")
        print(f"[smoke] joint error max {error.abs().max(dim=0).values.tolist()} rad")
        worst = 0.0
        for name in tiles:
            moved = (as_torch(scene[name].data.root_pos_w) - tile_start[name]).norm(
                dim=-1
            )
            worst = max(worst, moved.max().item())
            z = as_torch(scene[name].data.root_pos_w)[:, 2]
            print(
                f"[smoke] {name}: z {z.min().item():.4f} to {z.max().item():.4f} m, "
                f"moved {moved.max().item() * 1000:.2f} mm"
            )
        ok = arm_drift.max().item() < 0.002 and worst < 0.001
        print(f"[smoke] {'PASS' if ok else 'FAIL'}")

        sim = env.unwrapped.sim
        while args.hold and sim.is_headless_or_exist_active_visualizer():
            with torch.inference_mode():
                env.step(goals)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
