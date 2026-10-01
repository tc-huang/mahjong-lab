"""Serve an Isaac Lab mahjong task to a LeRobot client over WebSocket.

The task runs here, in Isaac Lab's Python; env.lightbox.lerobot_plugin drives it
from the repository's uv environment, with LeRobot, through env.remote.

Each client step is one frame at 30 fps, as the datasets sample the episodes:
the action, absolute joint targets in radians, is held for the two control
steps (60 Hz) of a frame. The observation is the joint positions in radians
(agent_pos) and the side_cam and gripper_cam RGB frames (pixels). A reset lays
the tiles, and the tray, out as the scripted runner does, from one rng per
environment, seeded as gymnasium seeds vector envs, and lets them settle. An
episode is terminated, with is_success, once the task's success check passes,
and truncated after the task's time. The client can also get the task's
instruction (task_description, task), _max_episode_steps and render, the last
side_cam frames.

The cameras render with RTX on PhysX, and on Newton with Newton's Warp ray
tracer, which needs no Kit and so runs on the CPU image too, e.g.:

    docker run --rm -p 127.0.0.1:8765:8765 --cpus 4 --memory 8g \
        -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache \
        -e PYTHONPATH=/workspace/src -w /workspace isaaclab3-newton-cpu:c9f9e22 \
        /opt/IsaacLab/.venv/bin/python -m env.lightbox.isaaclab.serve \
        --task Mahjong-L3b-TrayRect-SO101-v0 --num_envs 2 --host 0.0.0.0 \
        --device cpu physics=newton_mjwarp

The simulation stays up between clients, so lerobot-eval can run again
without relaunching Isaac Lab; Ctrl+C stops it.
"""

import argparse
import contextlib
import io
import sys
from typing import TYPE_CHECKING, cast

import gymnasium as gym
import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.common import apply_env_overrides
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

from env.lightbox.isaaclab.env_cfg import JOINTS, add_cameras
from env.lightbox.isaaclab.layout import Layout, read_layout
from env.lightbox.isaaclab.scripted import (
    CAMERAS,
    SETTLE_STEPS,
    TASKS,
    VIDEO_FPS,
    as_numpy,
    instruction,
    joint_range,
    newton_episode,
    sample,
)
from env.remote.server import EnvServer

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

CALLS = ("task_description", "task", "_max_episode_steps", "render")
ATTRS = ("task_description", "task", "_max_episode_steps")


class MahjongVectorEnv:
    """An Isaac Lab mahjong env as the vector env EnvServer serves."""

    def __init__(self, env: "ManagerBasedRLEnv", layout: Layout, *, max_seconds, seed):
        from env.lightbox.newton.scene import yaw_quat

        self.env = env
        self.layout = layout
        self.yaw_quat = yaw_quat
        # The Newton example's kinematics and sampling; never stepped.
        self.helper = newton_episode(env.unwrapped.cfg.task, layout)
        lab = env.unwrapped
        self.scene, self.device = lab.scene, lab.device
        self.num_envs = self.scene.num_envs
        self.robot = self.scene["robot"]
        self.joint_ids, _ = self.robot.find_joints(list(JOINTS), preserve_order=True)
        self.origins = as_numpy(self.scene.env_origins)
        self.env_ids = torch.arange(self.num_envs, device=self.device)
        self.control_steps = max(1, round(1 / (VIDEO_FPS * lab.step_dt)))
        self.max_steps = round(max_seconds * VIDEO_FPS)
        self.instruction = instruction(env.unwrapped.cfg.task)
        self.joint_range = joint_range(self.helper)
        self.rng = np.random.default_rng(seed)
        self.elapsed = 0
        self.frames: dict[str, np.ndarray] = {}

        camera = self.scene[CAMERAS[0]].cfg
        self.metadata = {"render_fps": VIDEO_FPS}
        self.single_observation_space = gym.spaces.Dict(
            {
                "agent_pos": gym.spaces.Box(
                    -np.inf, np.inf, (len(JOINTS),), np.float32
                ),
                "pixels": gym.spaces.Dict(
                    {
                        name: gym.spaces.Box(
                            0, 255, (camera.height, camera.width, 3), np.uint8
                        )
                        for name in CAMERAS
                    }
                ),
            }
        )
        self.single_action_space = gym.spaces.Box(
            self.joint_range[:, 0], self.joint_range[:, 1], dtype=np.float32
        )

    def _write_poses(self, name, poses):
        """Teleport an entity to (num_envs, 7) poses in the scene frame."""
        poses = np.array(poses, dtype=float)
        poses[:, :3] += self.origins
        entity = self.scene[name]
        entity.write_root_pose_to_sim_index(
            root_pose=torch.tensor(poses, dtype=torch.float32, device=self.device),
            env_ids=self.env_ids,
        )
        entity.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(self.num_envs, 6, device=self.device),
            env_ids=self.env_ids,
        )

    def _rngs(self, seed):
        if seed is None:
            return [
                np.random.default_rng(self.rng.integers(2**63))
                for _ in range(self.num_envs)
            ]
        if isinstance(seed, int):
            seed = [seed + e for e in range(self.num_envs)]
        if len(seed) != self.num_envs:
            raise ValueError(f"{len(seed)} seeds for {self.num_envs} environments")
        return [np.random.default_rng(s) for s in seed]

    def _observe(self):
        q = as_numpy(self.robot.data.joint_pos)[:, self.joint_ids].astype(np.float32)
        for name in CAMERAS:
            rgb = self.scene[name].data.output["rgb"]
            rgb = rgb.torch if hasattr(rgb, "torch") else rgb
            self.frames[name] = rgb[..., :3].detach().cpu().numpy().astype(np.uint8)
        return {"agent_pos": q, "pixels": dict(self.frames)}

    def reset(self, seed=None, options=None):
        starts = [sample(self.helper, self.layout, rng) for rng in self._rngs(seed)]
        self.env.reset()
        for i, name in enumerate(self.layout.tiles):
            self._write_poses(
                f"tile_{name}",
                [[*tiles[i][0], *self.yaw_quat(tiles[i][1])] for tiles, _ in starts],
            )
        if self.layout.tray is not None:
            rot = self.layout.tray.pose.rot
            self._write_poses("tray", [[*tray, *rot] for _, tray in starts])
        hold = torch.tensor(
            as_numpy(self.robot.data.joint_pos)[:, self.joint_ids],
            dtype=torch.float32,
            device=self.device,
        )
        for _ in range(SETTLE_STEPS):
            self.env.step(hold)
        self.elapsed = 0
        return self._observe(), {}

    def step(self, action):
        target = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        terminated = np.zeros(self.num_envs, bool)
        # An environment done in the first control step is reset by Isaac
        # Lab before the second; the client ignores it from then on.
        for _ in range(self.control_steps):
            with torch.inference_mode():
                _, _, done, _, _ = self.env.step(target)
            terminated |= done.cpu().numpy().astype(bool)
        self.elapsed += 1
        truncated = np.full(self.num_envs, self.elapsed >= self.max_steps) & ~terminated
        reward = np.zeros(self.num_envs, np.float32)
        return (
            self._observe(),
            reward,
            terminated,
            truncated,
            {"is_success": terminated},
        )

    def call(self, name, *args, **kwargs):
        if name == "render":
            return tuple(self.frames[CAMERAS[0]])
        return self.get_attr(name)

    def get_attr(self, name):
        if name in ("task_description", "task"):
            return (self.instruction,) * self.num_envs
        if name == "_max_episode_steps":
            return (self.max_steps,) * self.num_envs
        raise AttributeError(name)

    def close(self):
        """The runner closes the Isaac Lab env."""


def use_newton_renderer(env_cfg) -> None:
    """Render the cameras with Newton's Warp ray tracer, which needs no Kit."""
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    for name in CAMERAS:
        getattr(env_cfg.scene, name).renderer_cfg = NewtonWarpRendererCfg()


def main():
    cast(io.TextIOWrapper, sys.stdout).reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", default="Mahjong-L3b-TrayRect-SO101-v0", choices=TASKS
    )
    parser.add_argument("--num_envs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_seconds", type=float, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--once", action="store_true", help="exit after the first client"
    )
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    add_launcher_args(parser)
    parser.set_defaults(device=None, visualizer=["none"])
    args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
    sys.argv = [sys.argv[0]] + hydra_args

    env_cfg, _ = resolve_task_config(args.task, "")
    apply_env_overrides(args, env_cfg)
    layout = read_layout(env_cfg.task)
    max_seconds = args.max_seconds or env_cfg.episode_length_s
    # The server ends episodes at the task's time itself; the task's success
    # termination stays.
    env_cfg.terminations.time_out = None
    add_cameras(env_cfg)
    physics = type(env_cfg.sim.physics).__name__
    if physics.startswith("Newton"):
        use_newton_renderer(env_cfg)
    else:
        args.enable_cameras = True
    args.device = env_cfg.sim.device
    print(f"[remote env] {args.task} on {physics}, {args.num_envs} environments")
    with (
        launch_simulation(env_cfg, args),
        contextlib.closing(
            cast("ManagerBasedRLEnv", gym.make(args.task, cfg=env_cfg))
        ) as env,
    ):
        served = MahjongVectorEnv(env, layout, max_seconds=max_seconds, seed=args.seed)
        server = EnvServer(
            served,
            calls=CALLS,
            attrs=ATTRS,
            extra={
                "task": args.task,
                "physics": physics,
                "instruction": served.instruction,
                "joint_names": list(JOINTS),
                "joint_range": served.joint_range.tolist(),
                "fps": VIDEO_FPS,
            },
        )
        with contextlib.suppress(KeyboardInterrupt):
            server.serve(args.host, args.port, once=args.once)


if __name__ == "__main__":
    main()
