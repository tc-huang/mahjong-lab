"""Print what the physics backend applies to the arm's joints, for one environment.

Holds the arm at its start pose for 30 control steps and prints, at steps 0,
5 and 29, the joint positions, their targets, and Isaac Lab's applied and
computed torques; then the USD drive and joint attributes of the spawned arm
and the physics scene's gravity. It found the PhysX sag of 2026-10-01
(src/env/lightbox/notes/2026-10-01-isaaclab-bringup.md): targets reached the joints but
the arm's USD had no UsdPhysics drive, so PhysX applied none. Note that
applied_torque is Isaac Lab's estimate, not what PhysX applied.

    python -m env.lightbox.isaaclab.diag_drives --viz none [physics=newton_mjwarp]
"""

import argparse
import contextlib
import sys
from typing import TYPE_CHECKING, cast

import gymnasium as gym
from isaaclab.app import add_launcher_args, launch_simulation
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
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    add_launcher_args(parser)
    parser.set_defaults(device=None, visualizer=["none"])
    args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
    sys.argv = [sys.argv[0]] + hydra_args
    cfg, _ = resolve_task_config(TASK, "")
    apply_env_overrides(args, cfg)
    args.device = cfg.sim.device
    with (
        launch_simulation(cfg, args),
        contextlib.closing(cast("ManagerBasedRLEnv", gym.make(TASK, cfg=cfg))) as env,
    ):
        env.reset()
        robot = env.unwrapped.scene["robot"]
        ids, _ = robot.find_joints(list(JOINTS), preserve_order=True)
        hold = as_torch(robot.data.joint_pos)[:, ids].clone()
        for step in range(30):
            env.step(hold)
            if step not in (0, 5, 29):
                continue
            print(
                f"[diag] step {step} q {as_torch(robot.data.joint_pos)[0, ids].tolist()}"
            )
            print(
                f"[diag]   target {as_torch(robot.data.joint_pos_target)[0, ids].tolist()}"
            )
            for field in ("applied_torque", "computed_torque"):
                value = getattr(robot.data, field, None)
                if value is not None:
                    rounded = [round(x, 3) for x in as_torch(value)[0, ids].tolist()]
                    print(f"[diag]   {field} {rounded}")

        # After the launch: pxr comes with Kit, or with usd-core without it.
        from pxr import UsdPhysics

        stage = env.unwrapped.sim.stage
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.RevoluteJoint) and "env_0" in str(prim.GetPath()):
                attrs = {
                    a.GetName(): a.Get()
                    for a in prim.GetAttributes()
                    if any(k in a.GetName() for k in ("drive", "Joint", "armature"))
                }
                print(f"[diag] {prim.GetName()} {prim.GetAppliedSchemas()} {attrs}")
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                scene = UsdPhysics.Scene(prim)
                print(
                    f"[diag] {prim.GetPath()} gravity "
                    f"{scene.GetGravityMagnitudeAttr().Get()} "
                    f"{scene.GetGravityDirectionAttr().Get()}"
                )


if __name__ == "__main__":
    main()
