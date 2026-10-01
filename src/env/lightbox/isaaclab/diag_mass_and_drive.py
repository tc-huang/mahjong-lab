"""Tell apart the causes of an arm that does not hold its pose, for one environment.

Prints each link's runtime center of mass, then holds the arm for 1 s and
prints the joint errors. --no_gravity turns the arm's gravity off; --drive
force|acceleration authors that UsdPhysics drive type on its joints. On
2026-10-01 (src/env/lightbox/notes/2026-10-01-isaaclab-bringup.md), PhysX
and Newton had the same masses and centers of mass, the sag vanished without
gravity, and a force drive held the arm as Newton does (errors under 1 mrad);
an acceleration drive held it about 20 times looser.

    python -m env.lightbox.isaaclab.diag_mass_and_drive --viz none \
        [--no_gravity] [--drive force]
"""

import argparse
import contextlib
import sys
from typing import TYPE_CHECKING, cast

import gymnasium as gym
import isaaclab.sim as sim_utils
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg
from isaaclab_rl.entrypoints.common import apply_env_overrides
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import env.lightbox.isaaclab  # noqa: F401  (registers the tasks)
from env.lightbox.isaaclab.env_cfg import JOINTS

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

TASK = "Mahjong-L6-RackTwo-SO101-v0"


def as_torch(value):
    return value.torch if hasattr(value, "torch") else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--no_gravity", action="store_true")
    parser.add_argument("--drive", choices=("force", "acceleration"), default=None)
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    add_launcher_args(parser)
    parser.set_defaults(device=None, visualizer=["none"])
    args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
    sys.argv = [sys.argv[0]] + hydra_args
    cfg, _ = resolve_task_config(TASK, "")
    apply_env_overrides(args, cfg)
    args.device = cfg.sim.device
    spawn = cfg.scene.robot.spawn
    if args.no_gravity:
        spawn.rigid_props = PhysxRigidBodyCfg(disable_gravity=True)
    if args.drive:
        spawn.joint_drive_props = sim_utils.JointDrivePropertiesCfg(
            drive_type=args.drive
        )
        spawn.joint_drive_props_create_if_missing = True
    with (
        launch_simulation(cfg, args),
        contextlib.closing(cast("ManagerBasedRLEnv", gym.make(TASK, cfg=cfg))) as env,
    ):
        env.reset()
        robot = env.unwrapped.scene["robot"]
        coms = as_torch(robot.data.body_com_pos_b)[0].tolist()
        for name, com in zip(robot.body_names, coms):
            print(f"[diag] com {name}: {[round(x, 6) for x in com]}")
        ids, _ = robot.find_joints(list(JOINTS), preserve_order=True)
        hold = as_torch(robot.data.joint_pos)[:, ids].clone()
        for _ in range(round(1.0 / env.unwrapped.step_dt)):
            env.step(hold)
        error = (as_torch(robot.data.joint_pos)[0, ids] - hold[0]).tolist()
        print(
            f"[diag] drive={args.drive} no_gravity={args.no_gravity} "
            f"joint error after 1 s: {[round(x, 4) for x in error]}"
        )


if __name__ == "__main__":
    main()
