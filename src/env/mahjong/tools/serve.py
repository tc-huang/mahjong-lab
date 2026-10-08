"""Serve a reach task to lerobot-eval over WebSocket, to evaluate a policy.

Runs in Isaac Lab's environment, e.g. on the GPU pod:

    python -m env.mahjong.tools.serve --num-tiles 7 --num-envs 42 \
        --lerobot-eval <pretrained_model> --n-episodes 126 \
        --physics isaacsim_physx --device cuda:0

lerobot-eval runs in the repository's uv environment, as LeRobot does not
install into Isaac Lab's, and drives the task through
env.lightbox.lerobot_plugin, as v0's serve.py does: each client step is one
control step, the action the six joints' absolute targets in radians, the
observation the joint positions (agent_pos) and front_cam and gripper_cam
(pixels). The task's own reset lays each episode out and its terminations end
it; the client takes an environment's first ending and ignores the episode
Isaac Lab then resets it into.

Episodes draw from episode_rng(--seed, environment, episode), --seed being
1,000,000 or more for evaluation. With --stratify, environment i's target is
the task's i % F-th face, of its F (42, or those of --faces): each reset,
the batch, moves every environment on to its next episode whose target is
that face, so with a multiple of F environments a batch holds every face
alike. --first-batch skips that many batches, to resume. --faces names a
set in FACE_SETS, whose task lays out one tile of each of its faces.

render, which lerobot-eval's videos take every step, gives front_cam at
half size: the videos are for people, and the full frames double the
transfer.

Each episode's outcome goes to <eval output>/episodes.jsonl, with where the
fixed jaw's tip was: its distance to the target face's center, its height
above the face, the tile it ended nearest, and how fast the joints turned
over the last second. Whatever the success terms, it also tells which tile
the tip went for: per tile on the pad, the target first, how close the tip
came and how many steps it spent over the face in the task's height band,
in all and in a row. src/reach_eval_summary.py summarizes the file.
"""

import _thread
import argparse
import contextlib
import io
import json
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

from env.mahjong.tasks.reach.spec import FACE_SETS
from env.mahjong.tools.runtime import PHYSICS, outcome, reach_cfg, session

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

CAMERAS = ("front_cam", "gripper_cam")
CALLS = ("task_description", "task", "_max_episode_steps", "render")
ATTRS = ("task_description", "task", "_max_episode_steps")
REPO = Path(__file__).resolve().parents[4]
EVAL_SEED = 1_000_000


class ReachVectorEnv:
    """A reach env as the vector env env.remote.server.EnvServer serves."""

    def __init__(
        self,
        env: "ManagerBasedRLEnv",
        *,
        stratify: bool,
        first_batch: int,
        log: Path | None,
    ):
        from isaaclab.managers import SceneEntityCfg

        from env.mahjong.assets import SO101_JOINTS
        from env.mahjong.faces import faces
        from env.mahjong.layout import read_layout
        from env.mahjong.tasks.reach.mdp.events import episode_term
        from env.mahjong.tasks.reach.mdp.terminations import GRIPPER
        from env.mahjong.tasks.reach.spec import CONTROL_HZ, reach_spec

        self.env = env
        self.num_envs = env.num_envs
        self.device = env.device
        self.term = episode_term(env)
        self.faces = [f.id for f in faces()]
        self.stratify = stratify
        self.batch = first_batch
        self.log = log
        self.fps = CONTROL_HZ
        self.max_steps = int(env.max_episode_length)
        self.joint_names = list(SO101_JOINTS)
        self.robot = SceneEntityCfg(
            "robot",
            joint_names=self.joint_names,
            body_names=[GRIPPER],
            preserve_order=True,
        )
        self.robot.resolve(env.scene)
        layout = read_layout()
        self.tip_in_gripper = torch.tensor(
            layout.fixed_jaw_tip_in_gripper, device=self.device
        )
        self.half_thickness = layout.tile_size[2] / 2
        self.tile_size = layout.tile_size
        self.height_band = reach_spec(env.cfg.num_tiles, env.cfg.faces).height_band_m
        tiles = env.scene["tiles"]
        self.body_face = [name.rsplit("_", 1)[0] for name in tiles.body_names]
        # Episode indices per environment whose target is its face.
        self.matches: list[list[int]] = [[] for _ in range(self.num_envs)]
        self.searched = [0] * self.num_envs

        robot = env.scene["robot"]
        limits = robot.data.joint_pos_limits.torch[0, self.robot.joint_ids]
        self.joint_range = limits.cpu().numpy().astype(np.float32)
        camera = env.scene[CAMERAS[0]].cfg
        self.metadata = {"render_fps": self.fps}
        self.single_observation_space = gym.spaces.Dict(
            {
                "agent_pos": gym.spaces.Box(-np.inf, np.inf, (6,), np.float32),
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
        self.instructions = [""] * self.num_envs
        self.targets = [""] * self.num_envs
        self.frames: dict[str, np.ndarray] = {}
        self.active = np.zeros(self.num_envs, bool)
        self.elapsed = 0
        self.episode_rows: list[list[int]] = []
        self.diag: dict[str, np.ndarray] = {}
        self.speeds = np.zeros((self.fps, self.num_envs), np.float32)

    def _episode_index(self, env_id: int, batch: int) -> int:
        """The batch-th episode of env_id whose target is its face."""
        from env.mahjong.tasks.reach.sampling import episode_rng

        drawn = self.term.sampler.faces
        want = drawn[env_id % len(drawn)]
        found = self.matches[env_id]
        while len(found) <= batch:
            k = self.searched[env_id]
            rng = episode_rng(self.term.seed, env_id, k)
            if self.term.sampler.sample(rng).target.face_id == want:
                found.append(k)
            self.searched[env_id] = k + 1
        return found[batch]

    def _observe(self, obs) -> dict:
        q = obs["policy"].cpu().numpy().astype(np.float32)
        for name in CAMERAS:
            self.frames[name] = (
                obs["images"][name][..., :3].cpu().numpy().astype(np.uint8)
            )
        return {"agent_pos": q, "pixels": dict(self.frames)}

    def _tip_metrics(self) -> dict[str, np.ndarray]:
        """Where the tip is over each tile on the pad, the target first."""
        from isaaclab.utils.math import matrix_from_quat, quat_apply

        from env.mahjong.tasks.reach.success import over_faces

        robot, tiles = self.env.scene["robot"], self.env.scene["tiles"]
        gripper = self.robot.body_ids[0]
        pos = robot.data.body_link_pos_w.torch[:, gripper]
        quat = robot.data.body_link_quat_w.torch[:, gripper]
        tip = pos + quat_apply(quat, self.tip_in_gripper.expand_as(pos))
        on_pad = self.term.on_pad
        tile_pos = torch.gather(
            tiles.data.body_link_pos_w.torch, 1, on_pad[..., None].expand(-1, -1, 3)
        )
        tile_quat = torch.gather(
            tiles.data.body_link_quat_w.torch, 1, on_pad[..., None].expand(-1, -1, 4)
        )
        rot = matrix_from_quat(tile_quat)
        local = torch.einsum("...ji,...j->...i", rot, tip[:, None, :] - tile_pos)
        horizontal = local[..., :2].norm(dim=-1)
        nearest = horizontal.argmin(dim=1)
        rows = torch.arange(self.num_envs, device=self.device)
        speed = robot.data.joint_vel.torch[:, self.robot.joint_ids].abs().amax(dim=1)
        over = over_faces(tip, tile_pos, rot, self.tile_size, self.height_band)
        return {
            "tile_mm": (horizontal * 1000).cpu().numpy(),
            "over": over.cpu().numpy(),
            "target_mm": (horizontal[:, 0] * 1000).cpu().numpy(),
            "height_mm": ((local[:, 0, 2] - self.half_thickness) * 1000).cpu().numpy(),
            "nearest_slot": nearest.cpu().numpy(),
            "nearest_body": on_pad[rows, nearest].cpu().numpy(),
            "nearest_mm": (horizontal[rows, nearest] * 1000).cpu().numpy(),
            "speed": speed.cpu().numpy(),
        }

    def reset(self, seed=None, options=None):
        if self.stratify:
            for env_id in range(self.num_envs):
                self.term.episodes[env_id] = self._episode_index(env_id, self.batch)
        # As step() is: the terms' buffers it makes may not change outside.
        with torch.inference_mode():
            obs, _ = self.env.reset()
        self.batch += 1
        self.instructions = list(self.term.instructions)
        # Isaac Lab resets an environment within the step that ends it, so
        # what is reported of an episode is kept here.
        self.targets = [self.faces[i] for i in self.term.target_face.tolist()]
        self.episode_rows = self.env.extras["episode"].cpu().tolist()
        self.active[:] = True
        self.elapsed = 0
        self.speeds[:] = 0
        metrics = self._tip_metrics()
        # The tiles' poses update with the first step, so no minimum yet.
        self.diag = dict(metrics, min_target_mm=np.full(self.num_envs, np.inf))
        # Per tile on the pad, the target first: how close the tip came, and
        # how many steps it spent over the face, in all and in a row, still
        # or not.
        tiles = metrics["over"].shape
        self.slot_face = [
            [self.body_face[b] for b in row] for row in self.term.on_pad.tolist()
        ]
        self.diag["min_tile_mm"] = np.full(tiles, np.inf)
        self.diag["over_steps"] = np.zeros(tiles, int)
        self.diag["over_run"] = np.zeros(tiles, int)
        self.diag["over_run_max"] = np.zeros(tiles, int)
        return self._observe(obs), {}

    def step(self, action):
        target = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            obs, _, terminated, truncated, _ = self.env.step(target)
        manager = self.env.termination_manager
        terminated = terminated.cpu().numpy().astype(bool)
        truncated = truncated.cpu().numpy().astype(bool)
        success = manager.get_term("success").cpu().numpy().astype(bool)
        done = terminated | truncated
        self.elapsed += 1
        # Isaac Lab has already reset the environments that ended, so their
        # metrics stay those of the step before.
        metrics = self._tip_metrics()
        going = self.active & ~done
        for key, value in metrics.items():
            self.diag[key][going] = value[going]
        self.diag["min_target_mm"][going] = np.minimum(
            self.diag["min_target_mm"][going], metrics["target_mm"][going]
        )
        d = self.diag
        d["min_tile_mm"][going] = np.minimum(
            d["min_tile_mm"][going], metrics["tile_mm"][going]
        )
        over = metrics["over"][going]
        d["over_steps"][going] += over
        d["over_run"][going] = np.where(over, d["over_run"][going] + 1, 0)
        d["over_run_max"][going] = np.maximum(
            d["over_run_max"][going], d["over_run"][going]
        )
        self.speeds[self.elapsed % self.fps, going] = metrics["speed"][going]
        for env_id in np.flatnonzero(self.active & done):
            self._write(int(env_id), outcome(self.env, int(env_id)))
        self.active &= ~done
        return (
            self._observe(obs),
            np.zeros(self.num_envs, np.float32),
            terminated,
            truncated,
            {"is_success": success},
        )

    def _write(self, env_id: int, how: str) -> None:
        target = self.targets[env_id]
        nearest = self.body_face[int(self.diag["nearest_body"][env_id])]
        row = {
            "batch": self.batch - 1,
            "episode": self.episode_rows[env_id],
            "target": target,
            "instruction": self.instructions[env_id],
            "outcome": how,
            "steps": self.elapsed,
            "min_target_mm": round(float(self.diag["min_target_mm"][env_id]), 1),
            "final_target_mm": round(float(self.diag["target_mm"][env_id]), 1),
            "final_height_mm": round(float(self.diag["height_mm"][env_id]), 1),
            "nearest_is_target": int(self.diag["nearest_slot"][env_id]) == 0,
            "nearest_face": nearest,
            "nearest_mm": round(float(self.diag["nearest_mm"][env_id]), 1),
            "max_speed_last_s": round(float(self.speeds[:, env_id].max()), 3),
            # Whatever the success terms: which tile the tip went for.
            "closest_face": self.slot_face[env_id][
                int(self.diag["min_tile_mm"][env_id].argmin())
            ],
            "min_tile_mm": [
                round(float(v), 1) for v in self.diag["min_tile_mm"][env_id]
            ],
            "over_steps": self.diag["over_steps"][env_id].tolist(),
            "over_run_max": self.diag["over_run_max"][env_id].tolist(),
            "faces": self.slot_face[env_id],
        }
        print(f"[serve] {json.dumps(row)}")
        if self.log is not None:
            with self.log.open("a") as f:
                f.write(json.dumps(row) + "\n")

    def call(self, name, *args, **kwargs):
        if name == "render":
            return tuple(self.frames[CAMERAS[0]][:, ::2, ::2])
        return self.get_attr(name)

    def get_attr(self, name):
        if name in ("task_description", "task"):
            return tuple(self.instructions)
        if name == "_max_episode_steps":
            return (self.max_steps,) * self.num_envs
        raise AttributeError(name)

    def close(self):
        """main() closes the Isaac Lab env."""


def start_lerobot_eval(args, task: str) -> subprocess.Popen:
    """lerobot-eval of args.lerobot_eval against this server, in the
    repository's uv environment."""
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    command = [
        uv, "run", "--frozen", "--no-dev", "lerobot-eval",
        f"--policy.path={args.lerobot_eval}",
        "--env.discover_packages_path=env.lightbox.lerobot_plugin",
        "--env.type=mahjong",
        f"--env.task={task}",
        f"--env.cameras=[{','.join(CAMERAS)}]",
        f"--env.url=ws://127.0.0.1:{args.port}",
        # The first uv sync and a pod's first Kit start each take minutes.
        "--env.connect_timeout_s=1800",
        "--env.report_every=300",
        f"--eval.batch_size={args.num_envs}",
        f"--eval.n_episodes={args.n_episodes}",
        f"--output_dir={args.eval_output_dir}",
        *args.eval_arg,
    ]  # fmt: skip
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    print(f"[serve] starting {' '.join(command)}")
    return subprocess.Popen(command, cwd=REPO, env=env)


def stop_serving_when_done(
    client: subprocess.Popen, serving: threading.Event, done: threading.Event
) -> None:
    """Stop the server once it serves if the client has exited without ending
    its session, so the job does not wait forever."""

    def watch():
        client.wait()
        time.sleep(5)
        while not done.is_set():
            if serving.is_set():
                print(f"[serve] lerobot-eval exited with {client.returncode}")
                _thread.interrupt_main()
                return
            time.sleep(1)

    threading.Thread(target=watch, daemon=True).start()


def main() -> None:
    cast(io.TextIOWrapper, sys.stdout).reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-tiles", type=int, required=True)
    parser.add_argument("--num-envs", type=int, default=42)
    parser.add_argument("--faces", choices=FACE_SETS, default=None)
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    parser.add_argument(
        "--stratify", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--first-batch", type=int, default=0)
    parser.add_argument("--physics", choices=PHYSICS, default="isaacsim_physx")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--lerobot-eval", type=Path, default=None, metavar="CHECKPOINT")
    parser.add_argument("--n-episodes", type=int, default=42)
    parser.add_argument("--eval-output-dir", type=Path, default=None)
    parser.add_argument(
        "--eval-arg",
        action="append",
        default=[],
        help="one more lerobot-eval argument, e.g. --eval-arg=--policy.n_action_steps=10",
    )
    args = parser.parse_args()

    from env.mahjong.tasks.reach.config.so101 import task_id

    task = task_id(args.num_tiles, args.faces)
    if args.eval_output_dir is None:
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        args.eval_output_dir = REPO / "outputs/eval" / f"{task}_{stamp}"
    args.eval_output_dir.mkdir(parents=True, exist_ok=True)
    client = None
    serving, done = threading.Event(), threading.Event()
    if args.lerobot_eval:
        # Before Kit starts: its launch changes this process's environment.
        client = start_lerobot_eval(args, task)
        stop_serving_when_done(client, serving, done)

    from env.remote.server import EnvServer

    with session(args.physics, args.device):
        from isaaclab.envs import ManagerBasedRLEnv

        cfg = reach_cfg(
            args.num_tiles,
            num_envs=args.num_envs,
            physics=args.physics,
            device=args.device,
            seed=args.seed,
            faces=args.faces,
        )
        with contextlib.closing(ManagerBasedRLEnv(cfg)) as env:
            # On PhysX, until the simulation has stepped once, RTX shows a
            # reset as the scene was before it: the arm at its USD pose and
            # no tiles. A reset and a step holding the arm still take that;
            # the client's resets pick their episodes themselves.
            with torch.inference_mode():
                obs, _ = env.reset()
                env.step(obs["policy"])
            served = ReachVectorEnv(
                env,
                stratify=args.stratify,
                first_batch=args.first_batch,
                log=args.eval_output_dir / "episodes.jsonl",
            )
            print(f"[serve] {task} on {args.physics}, {args.num_envs} environments")
            server = EnvServer(
                served,
                calls=CALLS,
                attrs=ATTRS,
                extra={
                    "task": task,
                    "physics": args.physics,
                    "instruction": None,
                    "joint_names": served.joint_names,
                    "joint_range": served.joint_range.tolist(),
                    "fps": served.fps,
                },
            )
            serving.set()
            with contextlib.suppress(KeyboardInterrupt):
                server.serve(args.host, args.port, once=True)
            done.set()
            code = client.wait() if client is not None else 0
            print(f"[serve] lerobot-eval exited with {code}: {args.eval_output_dir}")
            # Kit's shutdown ends the process with 0 itself, so a failure has
            # to skip it to reach the job's status.
            if code:
                sys.stdout.flush()
                os._exit(code)


if __name__ == "__main__":
    main()
