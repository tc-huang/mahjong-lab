"""Check that the policies' kinematic model matches the arm Isaac Lab simulates.

Sets each environment's arm to random joint angles, updates kinematics without
stepping, and compares every link's world pose from Isaac Lab with forward
kinematics of env.lightbox.isaaclab.kinematics.arm_mj_model(), placed where the layout
puts the arm. Takes Isaac Lab's launcher arguments and presets, e.g.

    python -m env.lightbox.isaaclab.check_kinematics --num_envs 8 --device cpu \
        --viz none physics=newton_mjwarp
"""

import argparse
import contextlib
import math
import sys
from typing import TYPE_CHECKING, cast

import gymnasium as gym
import mujoco
import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.common import apply_env_overrides
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import env.lightbox.isaaclab  # noqa: F401  (registers the tasks)
from env.lightbox.isaaclab.env_cfg import JOINTS
from env.lightbox.isaaclab.kinematics import LINKS, arm_mj_model, mj_body_name
from env.lightbox.isaaclab.layout import read_layout

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# Stay this far inside each joint's limits.
LIMIT_MARGIN = math.radians(5)
TOLERANCE_M = 1e-4
TOLERANCE_RAD = 1e-3


def as_numpy(value):
    value = value.torch if hasattr(value, "torch") else value
    return value.detach().cpu().numpy()


def quat_angle(a_xyzw, b_xyzw):
    """Angle between two rotations given as (x, y, z, w) quaternions."""
    dot = abs(float(np.dot(a_xyzw, b_xyzw)))
    return 2 * math.acos(min(1.0, dot))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Mahjong-Sequence-SO101-v0")
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    add_launcher_args(parser)
    parser.set_defaults(device=None, visualizer=["none"])
    args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
    sys.argv = [sys.argv[0]] + hydra_args

    arm = read_layout("sequence").arm

    env_cfg, _ = resolve_task_config(args.task, "")
    apply_env_overrides(args, env_cfg)
    # The Kit launcher needs a device; take the one the config resolved.
    args.device = env_cfg.sim.device
    rng = np.random.default_rng(args.seed)
    with (
        launch_simulation(env_cfg, args),
        contextlib.closing(
            cast("ManagerBasedRLEnv", gym.make(args.task, cfg=env_cfg))
        ) as env,
    ):
        env.reset()
        # After the launch: Newton reads the USD with pxr, which comes with Kit.
        mj = arm_mj_model()
        data = mujoco.MjData(mj)
        qpos_adr = {}
        for name in JOINTS:
            joint = next(
                j
                for j in range(mj.njnt)
                if mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_JOINT, j).endswith(
                    f"_{name}"
                )
            )
            qpos_adr[name] = (mj.jnt_qposadr[joint], mj.jnt_range[joint])
        sim, scene = env.unwrapped.sim, env.unwrapped.scene
        robot = scene["robot"]
        joint_ids, _ = robot.find_joints(list(JOINTS), preserve_order=True)
        body_ids, body_names = robot.find_bodies(list(LINKS), preserve_order=True)
        n = scene.num_envs
        q = np.stack(
            [
                rng.uniform(lo + LIMIT_MARGIN, hi - LIMIT_MARGIN, n)
                for _, (lo, hi) in (qpos_adr[j] for j in JOINTS)
            ],
            axis=1,
        )
        robot.write_joint_position_to_sim_index(
            position=torch.tensor(q, dtype=torch.float32, device=sim.device),
            joint_ids=joint_ids,
        )
        sim.forward()
        scene.update(0.0)
        poses = as_numpy(robot.data.body_pose_w)[:, body_ids]
        origins = as_numpy(scene.env_origins)

        base = np.eye(4)
        x, y, z, w = arm.rot
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, np.array([w, x, y, z]))
        base[:3, :3] = mat.reshape(3, 3)
        worst_pos = worst_rot = 0.0
        for e in range(n):
            for name in JOINTS:
                data.qpos[qpos_adr[name][0]] = q[e, JOINTS.index(name)]
            mujoco.mj_kinematics(mj, data)
            base[:3, 3] = np.asarray(arm.pos) + origins[e]
            for b, name in enumerate(body_names):
                body = mujoco.mj_name2id(
                    mj, mujoco.mjtObj.mjOBJ_BODY, mj_body_name(LINKS[name])
                )
                want = base[:3, :3] @ data.xpos[body] + base[:3, 3]
                want_quat = np.zeros(4)
                mujoco.mju_mat2Quat(
                    want_quat, (base[:3, :3] @ data.xmat[body].reshape(3, 3)).ravel()
                )
                wq = np.array([*want_quat[1:], want_quat[0]])
                got = poses[e, b]
                worst_pos = max(worst_pos, float(np.linalg.norm(got[:3] - want)))
                worst_rot = max(worst_rot, quat_angle(got[3:], wq))
        ok = worst_pos < TOLERANCE_M and worst_rot < TOLERANCE_RAD
        print(
            f"[kinematics] {n} random poses, {len(body_names)} links {body_names}: "
            f"worst {worst_pos * 1000:.4f} mm, {math.degrees(worst_rot):.4f} deg "
            f"-> {'PASS' if ok else 'FAIL'}"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
