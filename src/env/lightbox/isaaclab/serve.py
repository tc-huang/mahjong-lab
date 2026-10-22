"""Serve an Isaac Lab mahjong task to a LeRobot client over WebSocket.

The task runs here, in Isaac Lab's Python; env.lightbox.lerobot_plugin drives it
from the repository's uv environment, with LeRobot, through env.remote.

Each client step is one frame at 30 fps, as the datasets sample the episodes:
the action, absolute joint targets in radians, is held for the two control
steps (60 Hz) of a frame. The observation is the joint positions in radians
(agent_pos) and the side_cam and gripper_cam RGB frames (pixels). A reset lays
the tiles, and the tray, out as the scripted runner does, from one rng per
environment, seeded as gymnasium seeds vector envs, and lets them settle;
options={"layout_seed": s} instead lays them out as scripted --seed s did,
from one rng drawn environment by environment, so a recorded episode can be
replayed from its start. An episode is terminated once the task's success
check passes, with is_success, or a reach task's failure check, and truncated
after the task's time. The client can also get each environment's
instruction (task_description, task), which in a reach task names the tile
its reset drew, _max_episode_steps and render, the last side_cam frames.

The cameras render with RTX on PhysX, and on Newton with Newton's Warp ray
tracer, which needs no Kit and so runs on the CPU image too, e.g.:

    docker run --rm -p 127.0.0.1:8765:8765 --cpus 4 --memory 8g \
        -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache \
        -e PYTHONPATH=/workspace/src -w /workspace isaaclab3-newton-cpu:c9f9e22 \
        /opt/IsaacLab/.venv/bin/python -m env.lightbox.isaaclab.serve \
        --task Mahjong-TrayRect-SO101-v0 --num_envs 2 --host 0.0.0.0 \
        --device cpu physics=newton_mjwarp

The simulation stays up between clients, so lerobot-eval can run again
without relaunching Isaac Lab; Ctrl+C stops it.

--lerobot_eval <checkpoint> runs lerobot-eval itself, in the repository's uv
environment, against this server: it starts before Isaac Lab, whose launch
changes this process's environment, and waits for the server to listen. The
server serves only it and exits with its status; its eval_info.json and
videos go to --eval_output_dir. With --viz kit the Kit viewport follows
env_0, e.g. on the VNC display of cloud/skypilot/isaaclab/lab.sh eval.

--viewport_video_dir, with --viz kit, records that viewport at 30 fps of
simulated time, as viewport_<n>.mp4 clips of --clip_seconds each, so the
episodes play smoothly afterwards however slowly they ran. A clip's frames
stay in memory until it is written, about 1.7 GB for 20 s at 1280 x 720,
and writing it pauses the simulation.
"""

import _thread
import argparse
import contextlib
import io
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

import gymnasium as gym
import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.common import apply_env_overrides
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

from env.lightbox.isaaclab import terminations
from env.lightbox.isaaclab.env_cfg import JOINTS, add_cameras, view_env0_in_kit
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
    use_newton_renderer,
)
from env.remote.server import EnvServer

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

CALLS = ("task_description", "task", "_max_episode_steps", "render")
ATTRS = ("task_description", "task", "_max_episode_steps")
REPO = Path(__file__).resolve().parents[4]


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
        task = env.unwrapped.cfg.task
        # A reach task's episodes each name their target; the task has one
        # instruction only when it has one target.
        self.instruction: str | None
        if layout.kind != "reach":
            self.instruction = instruction(task)
        elif len(layout.targets) == 1:
            self.instruction = instruction(task, layout.targets[0])
        else:
            self.instruction = None
        self.instructions = [self.instruction] * self.num_envs
        self.joint_range = joint_range(self.helper)
        self.rng = np.random.default_rng(seed)
        self.elapsed = 0
        self.frames: dict[str, np.ndarray] = {}
        # Seconds per stage, summed over the steps since the last report.
        self.timing = {"sim": 0.0, "observe": 0.0, "outside": 0.0}
        self.timed_steps = 0
        self.returned_at: float | None = None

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
        if options and options.get("layout_seed") is not None:
            rng = np.random.default_rng(options["layout_seed"])
            starts = [
                sample(self.helper, self.layout, rng) for _ in range(self.num_envs)
            ]
        else:
            starts = [sample(self.helper, self.layout, rng) for rng in self._rngs(seed)]
        self.env.reset()
        lab = self.env.unwrapped
        # Else the last episode's start makes every new layout's tiles count as
        # moved, and Isaac Lab resets the environments to the scene's default
        # layout while they settle.
        terminations.end_reach(lab)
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
        ended = np.zeros(self.num_envs, bool)
        for _ in range(SETTLE_STEPS):
            ended |= self._settle_step(hold)
        # Kit renders every render_interval physics steps (see
        # render_once_a_frame); end the settling on a render, so the last
        # control step of every client step renders.
        while lab._sim_step_counter % lab.cfg.sim.render_interval:
            ended |= self._settle_step(hold)
        if ended.any():
            raise RuntimeError(
                f"environments {np.flatnonzero(ended).tolist()} ended while "
                "settling, so Isaac Lab reset them to the scene's default layout"
            )
        if self.layout.kind == "reach":
            targets = [target for _, target in starts]
            task = lab.cfg.task
            self.instructions = [instruction(task, target) for target in targets]
            terminations.begin_reach(
                lab, [self.layout.targets.index(target) for target in targets]
            )
        self.elapsed = 0
        self.returned_at = None
        return self._observe(), {}

    def _settle_step(self, hold) -> np.ndarray:
        """One physics step holding the arm; which environments it ended."""
        _, _, done, _, _ = self.env.step(hold)
        return done.cpu().numpy().astype(bool)

    def step(self, action):
        start = time.perf_counter()
        if self.returned_at is not None:
            self.timing["outside"] += start - self.returned_at
        target = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        terminated = np.zeros(self.num_envs, bool)
        success = np.zeros(self.num_envs, bool)
        manager = self.env.unwrapped.termination_manager
        # An environment done in the first control step is reset by Isaac
        # Lab before the second; the client ignores it from then on.
        for _ in range(self.control_steps):
            with torch.inference_mode():
                _, _, done, _, _ = self.env.step(target)
            terminated |= done.cpu().numpy().astype(bool)
            # The reach tasks also terminate on failure.
            success |= manager.get_term("success").cpu().numpy().astype(bool)
        self.elapsed += 1
        truncated = np.full(self.num_envs, self.elapsed >= self.max_steps) & ~terminated
        reward = np.zeros(self.num_envs, np.float32)
        simulated = time.perf_counter()
        observation = self._observe()
        self.returned_at = time.perf_counter()
        self._time(simulated - start, self.returned_at - simulated)
        return (
            observation,
            reward,
            terminated,
            truncated,
            {"is_success": success},
        )

    def _time(self, sim: float, observe: float, every: int = 100) -> None:
        """Print the mean time per step of each stage every `every` steps:
        sim (physics and rendering), observe (frames off the GPU) and outside
        (encoding, transfer and the client, its policy included)."""
        self.timing["sim"] += sim
        self.timing["observe"] += observe
        self.timed_steps += 1
        if self.timed_steps < every:
            return
        stages = ", ".join(
            f"{name} {1000 * total / every:.0f} ms"
            for name, total in self.timing.items()
        )
        print(f"[remote env] per step over {every}: {stages}")
        self.timing = dict.fromkeys(self.timing, 0.0)
        self.timed_steps = 0

    def call(self, name, *args, **kwargs):
        if name == "render":
            return tuple(self.frames[CAMERAS[0]])
        return self.get_attr(name)

    def get_attr(self, name):
        if name in ("task_description", "task"):
            return tuple(self.instructions)
        if name == "_max_episode_steps":
            return (self.max_steps,) * self.num_envs
        raise AttributeError(name)

    def close(self):
        """The runner closes the Isaac Lab env."""


def record_viewport(env_cfg, out_dir: Path, clip_seconds: float) -> None:
    """Record the Kit viewport in back-to-back clips, one frame per client
    step: the steps render_once_a_frame renders on."""
    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg

    step_dt = env_cfg.sim.dt * env_cfg.decimation
    every = max(1, round(1 / (VIDEO_FPS * step_dt)))
    length = every * round(clip_seconds * VIDEO_FPS)
    env_cfg.video_recorders = [
        VideoRecorderCfg(
            source="visualizer:kit",
            output_dir=str(out_dir),
            output_filename_prefix="viewport",
            fps=VIDEO_FPS,
            video_length=length,
            video_interval=length,
            frame_stride=every,
        )
    ]


def render_once_a_frame(env_cfg) -> None:
    """Render once per client step instead of once per control step: Isaac
    Lab renders every render_interval physics steps whether a camera reads or
    not, and only the last control step's frames are observed. This halves
    the RTX work at 60 Hz control. The cameras' update_period, a frame less a
    margin for float32 timestamps, keeps any read from rendering in between."""
    control_steps = max(1, round(1 / (VIDEO_FPS * env_cfg.sim.dt * env_cfg.decimation)))
    env_cfg.sim.render_interval = env_cfg.decimation * control_steps
    for name in CAMERAS:
        getattr(env_cfg.scene, name).update_period = 0.75 / VIDEO_FPS


def start_lerobot_eval(args, eval_args) -> subprocess.Popen:
    """lerobot-eval of args.lerobot_eval against this server, in the
    repository's uv environment."""
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    command = [
        uv, "run", "--frozen", "--no-dev", "lerobot-eval",
        f"--policy.path={args.lerobot_eval}",
        "--env.discover_packages_path=env.lightbox.lerobot_plugin",
        "--env.type=mahjong",
        f"--env.task={args.task}",
        f"--env.url=ws://127.0.0.1:{args.port}",
        # The first uv sync and a pod's first Kit start each take minutes.
        "--env.connect_timeout_s=1800",
        "--env.report_every=100",
        f"--eval.batch_size={args.num_envs}",
        f"--eval.n_episodes={args.n_episodes}",
        f"--output_dir={args.eval_output_dir}",
        *eval_args,
    ]  # fmt: skip
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    print(f"[remote env] starting {' '.join(command)}")
    return subprocess.Popen(command, cwd=REPO, env=env)


def stop_serving_when_done(
    client: subprocess.Popen, serving: threading.Event, done: threading.Event
):
    """Stop the server once it serves if the client has exited without ending
    its session, e.g. failing while Isaac Lab launches, so the job does not
    wait forever."""

    def watch():
        client.wait()
        # Give a client that closed its session time to end it normally.
        time.sleep(5)
        while not done.is_set():
            if serving.is_set():
                print(f"[remote env] lerobot-eval exited with {client.returncode}")
                _thread.interrupt_main()
                return
            time.sleep(1)

    threading.Thread(target=watch, daemon=True).start()


def main():
    cast(io.TextIOWrapper, sys.stdout).reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Mahjong-TrayRect-SO101-v0", choices=TASKS)
    parser.add_argument("--num_envs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_seconds", type=float, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--once", action="store_true", help="exit after the first client"
    )
    parser.add_argument(
        "--lerobot_eval",
        type=Path,
        default=None,
        metavar="CHECKPOINT",
        help="run lerobot-eval of this pretrained_model against the server",
    )
    parser.add_argument("--n_episodes", type=int, default=50)
    parser.add_argument(
        "--eval_output_dir",
        type=Path,
        default=None,
        help="default: outputs/eval/<task>_<UTC time>",
    )
    parser.add_argument(
        "--eval_arg",
        action="append",
        default=[],
        help="one more lerobot-eval argument, e.g. --eval_arg=--seed=0",
    )
    parser.add_argument("--viewport_video_dir", type=Path, default=None)
    parser.add_argument("--clip_seconds", type=float, default=20.0)
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    add_launcher_args(parser)
    parser.set_defaults(device=None, visualizer=["none"])
    args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
    sys.argv = [sys.argv[0]] + hydra_args

    env_cfg, _ = resolve_task_config(args.task, "")
    apply_env_overrides(args, env_cfg)
    if "kit" in (args.visualizer or []):
        view_env0_in_kit(env_cfg)
    layout = read_layout(env_cfg.task)
    max_seconds = args.max_seconds or env_cfg.episode_length_s
    # The server ends episodes at the task's time itself; the task's success
    # termination stays.
    env_cfg.terminations.time_out = None
    add_cameras(env_cfg)
    render_once_a_frame(env_cfg)
    if args.viewport_video_dir:
        if "kit" not in (args.visualizer or []):
            parser.error("--viewport_video_dir needs --viz kit")
        record_viewport(env_cfg, args.viewport_video_dir, args.clip_seconds)
    physics = type(env_cfg.sim.physics).__name__
    if physics.startswith("Newton"):
        use_newton_renderer(env_cfg)
    else:
        args.enable_cameras = True
    args.device = env_cfg.sim.device
    print(f"[remote env] {args.task} on {physics}, {args.num_envs} environments")
    client = None
    serving, done = threading.Event(), threading.Event()
    if args.lerobot_eval:
        if args.eval_output_dir is None:
            stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
            args.eval_output_dir = Path("outputs/eval") / f"{args.task}_{stamp}"
        client = start_lerobot_eval(args, args.eval_arg)
        stop_serving_when_done(client, serving, done)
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
        serving.set()
        with contextlib.suppress(KeyboardInterrupt):
            server.serve(args.host, args.port, once=args.once or client is not None)
        done.set()
        code = client.wait() if client is not None else 0
        if client is not None:
            print(
                f"[remote env] lerobot-eval exited with {code}: {args.eval_output_dir}"
            )
        # Kit's shutdown ends the process with 0 itself, so a failure has to
        # skip it to reach the job's status.
        if code:
            sys.stdout.flush()
            os._exit(code)


if __name__ == "__main__":
    main()
