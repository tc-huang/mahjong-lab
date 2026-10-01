"""Run src/env/lightbox/newton/rack.py's scripted policy in the Isaac Lab mahjong tasks.

The policy, its kinematics, the tile sampling and the success check are the
Newton examples' own: a RackEpisode is built on the scene USD only for them,
and never stepped. Isaac Lab simulates, with whichever physics preset is
chosen; observations are converted to the scene's frame (world minus the
environment's origin), where the policy works. Every environment runs one
episode in lockstep with the others. E.g., on the CPU image:

    python -m env.lightbox.isaaclab.scripted_rack --task Mahjong-Sequence-SO101-v0 \
        --num_envs 4 --device cpu --viz none physics=newton_mjwarp

--video_dir adds the scenes' side_cam and gripper_cam and records each
environment's episode from both at 30 fps, as <env>_side_cam.mp4,
<env>_gripper_cam.mp4 and <env>_both.mp4 side by side, with result.json
telling which succeeded.

--dataset_dir adds the cameras too, and saves each environment's episode as
env.lightbox.newton.record_rack does, for src/data/sim_to_lerobot.py: at 30 fps, the
camera frames and joint positions observed and the joint targets then sent,
every other control step until the policy is done. Frames go to disk as they
come, so the episodes of many environments need no memory, and are saved
uncompressed, as compressing rendered frames takes longer than rendering them.
timing.json breaks down where the wall time went.
"""

import argparse
import contextlib
import io
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, cast

import gymnasium as gym
import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.common import apply_env_overrides
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import env.lightbox.isaaclab  # noqa: F401  (registers the tasks)
from env.lightbox.isaaclab.env_cfg import JOINTS, add_cameras
from env.lightbox.isaaclab.layout import tile_name

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# Task ids by the examples' --task names.
TASKS = {
    "Mahjong-Rack-SO101-v0": "rack",
    "Mahjong-Pick-SO101-v0": "pick",
    "Mahjong-Sequence-SO101-v0": "sequence",
}
SETTLE_STEPS = 10
RESULT_SETTLE_STEPS = 60
# LeRobot's SO-101 datasets are 30 fps; the policy acts at 60 Hz.
VIDEO_FPS = 30
CAMERAS = ("side_cam", "gripper_cam")


class Encoder:
    """Raw RGB frames piped to ffmpeg, encoded as H.264."""

    def __init__(self, path, width, height, fps):
        try:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            ffmpeg = "ffmpeg"
        # fmt: off
        command = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ]
        # fmt: on
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)

    def write(self, rgb):
        assert self.process.stdin is not None
        self.process.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def close(self):
        assert self.process.stdin is not None
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError("ffmpeg failed")


class EpisodeWriter:
    """One environment's episode as src/env/lightbox/newton/record_rack.py saves it: an
    uncompressed .npz, as np.savez writes it. Per-frame arrays are appended to
    raw files as they come, and packed when the episode is done."""

    def __init__(self, directory, frame_shapes):
        """frame_shapes: per-frame array name to (shape, dtype)."""
        directory.mkdir(parents=True, exist_ok=True)
        self.shapes = {k: (tuple(s), np.dtype(d)) for k, (s, d) in frame_shapes.items()}
        self.paths = {key: directory / f"{key}.raw" for key in self.shapes}
        self.files = {key: path.open("wb") for key, path in self.paths.items()}
        self.frames = 0

    def append(self, **frame):
        for key, value in frame.items():
            shape, dtype = self.shapes[key]
            value = np.ascontiguousarray(value, dtype=dtype)
            assert value.shape == shape, (key, value.shape)
            self.files[key].write(value.tobytes())
        self.frames += 1

    def save(self, path, **arrays):
        """Pack the frames and `arrays` into `path`, removing the raw files."""
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED, allowZip64=True) as npz:
            for key, file in self.files.items():
                file.close()
                shape, dtype = self.shapes[key]
                header = {
                    "descr": np.lib.format.dtype_to_descr(dtype),
                    "fortran_order": False,
                    "shape": (self.frames, *shape),
                }
                with (
                    npz.open(f"{key}.npy", "w", force_zip64=True) as out,
                    self.paths[key].open("rb") as raw,
                ):
                    np.lib.format.write_array_header_1_0(out, header)
                    shutil.copyfileobj(raw, out, 1 << 24)
                self.paths[key].unlink()
            for key, value in arrays.items():
                with npz.open(f"{key}.npy", "w", force_zip64=True) as out:
                    np.lib.format.write_array(out, np.asanyarray(value))


def as_numpy(value):
    value = value.torch if hasattr(value, "torch") else value
    return value.detach().cpu().numpy().astype(float)


def main():
    cast(io.TextIOWrapper, sys.stdout).reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Mahjong-Sequence-SO101-v0", choices=TASKS)
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_seconds", type=float, default=None)
    parser.add_argument("--video_dir", type=Path, default=None)
    parser.add_argument("--dataset_dir", type=Path, default=None)
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    add_launcher_args(parser)
    parser.set_defaults(device=None, visualizer=["none"])
    args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
    sys.argv = [sys.argv[0]] + hydra_args

    launch_start = time.monotonic()
    env_cfg, _ = resolve_task_config(args.task, "")
    apply_env_overrides(args, env_cfg)
    # The Kit launcher needs a device; take the one the config resolved.
    args.device = env_cfg.sim.device
    if args.video_dir or args.dataset_dir:
        add_cameras(env_cfg)
        args.enable_cameras = True
    with (
        launch_simulation(env_cfg, args),
        contextlib.closing(
            cast("ManagerBasedRLEnv", gym.make(args.task, cfg=env_cfg))
        ) as env,
    ):
        # After the launch: in Kit, pxr and friends come with the app.
        from env.lightbox.newton.rack import TASKS as EXAMPLE_TASKS
        from env.lightbox.newton.rack import RackEpisode, tiles_in_rack
        from env.lightbox.newton.scene import Sim, open_scene
        from env.lightbox.newton.scene import yaw_quat as yaw_quat_xyzw

        task = TASKS[args.task]
        scene_path, key, max_seconds = EXAMPLE_TASKS[task][:3]
        stage = open_scene(path=scene_path)
        # Kinematics, tile sampling and the rack's geometry; never stepped.
        helper = RackEpisode(stage, Sim(stage), key)

        unwrapped = env.unwrapped
        scene, device = unwrapped.scene, unwrapped.device
        n = scene.num_envs
        robot = scene["robot"]
        joint_ids, _ = robot.find_joints(list(JOINTS), preserve_order=True)
        on_pad = [f"tile_{tile_name(p)}" for p in helper.on_pad]
        order = [f"tile_{tile_name(p)}" for p in helper.paths]
        origins = as_numpy(scene.env_origins)
        env_ids = torch.arange(n, device=device)

        rng = np.random.default_rng(args.seed)
        placements = [helper.sample_tiles(rng) for _ in range(n)]
        env.reset()
        for i, name in enumerate(on_pad):
            pose = np.array(
                [
                    [
                        *(placements[e][i][0] + origins[e]),
                        *yaw_quat_xyzw(placements[e][i][1]),
                    ]
                    for e in range(n)
                ]
            )
            scene[name].write_root_pose_to_sim_index(
                root_pose=torch.tensor(pose, dtype=torch.float32, device=device),
                env_ids=env_ids,
            )
            scene[name].write_root_velocity_to_sim_index(
                root_velocity=torch.zeros(n, 6, device=device), env_ids=env_ids
            )
        hold = torch.tensor(
            as_numpy(robot.data.joint_pos)[:, joint_ids],
            dtype=torch.float32,
            device=device,
        )
        for _ in range(SETTLE_STEPS):
            env.step(hold)

        cameras = args.video_dir or args.dataset_dir
        every = max(1, round(1 / (VIDEO_FPS * unwrapped.step_dt)))
        limit = round((args.max_seconds or max_seconds) / unwrapped.step_dt)
        timing = dict.fromkeys(("policy", "step", "camera", "encode"), 0.0)
        timing["launch"] = time.monotonic() - launch_start
        grab_times = []

        encoders = {}
        if args.video_dir:
            args.video_dir.mkdir(parents=True, exist_ok=True)
            width, height = scene[CAMERAS[0]].cfg.width, scene[CAMERAS[0]].cfg.height
            for e in range(n):
                for name in CAMERAS:
                    path = args.video_dir / f"env{e}_{name}.mp4"
                    encoders[e, name] = Encoder(path, width, height, VIDEO_FPS)
                path = args.video_dir / f"env{e}_both.mp4"
                encoders[e, "both"] = Encoder(path, 2 * width, height, VIDEO_FPS)

        episodes = []
        if args.dataset_dir:
            from env.lightbox.newton.record_rack import INSTRUCTIONS

            width, height = scene[CAMERAS[0]].cfg.width, scene[CAMERAS[0]].cfg.height
            frame_shapes = {
                "state": ((len(JOINTS),), np.float32),
                "action": ((len(JOINTS),), np.float32),
                "env_state": ((7 * len(on_pad),), np.float32),
                **{f"image_{c}": ((height, width, 3), np.uint8) for c in CAMERAS},
            }
            for e in range(n):
                partial = args.dataset_dir / ".partial" / f"env{e:02d}"
                episodes.append(EpisodeWriter(partial, frame_shapes))

        def grab():
            """Each camera's current RGB frames, (num_envs, height, width, 3)."""
            tic = time.monotonic()
            out = {}
            for name in CAMERAS:
                rgb = scene[name].data.output["rgb"]
                rgb = rgb.torch if hasattr(rgb, "torch") else rgb
                out[name] = rgb[..., :3].detach().cpu().numpy()
            grab_times.append(time.monotonic() - tic)
            timing["camera"] += grab_times[-1]
            return out

        def encode(frames):
            tic = time.monotonic()
            for e in range(n):
                for name in CAMERAS:
                    encoders[e, name].write(frames[name][e])
                both = np.concatenate([frames[name][e] for name in CAMERAS], axis=1)
                encoders[e, "both"].write(both)
            timing["encode"] += time.monotonic() - tic

        def poses(names):
            """Per environment, the tiles' poses in the scene frame (x, y, z,
            qx, qy, qz, qw), as the policy observes them."""
            out = np.stack([as_numpy(scene[t].data.root_pose_w) for t in names], axis=1)
            out[:, :, :3] -= origins[:, None, :]
            return out

        policies = [helper.make_policy() for _ in range(n)]
        errors: list[str | None] = [None] * n
        actions = hold.clone()
        start, steps = time.monotonic(), 0
        while steps < limit and not all(
            p.done or errors[e] for e, p in enumerate(policies)
        ):
            tic = time.monotonic()
            q = as_numpy(robot.data.joint_pos)[:, joint_ids]
            tiles = poses(order)
            acted = []
            for e, policy in enumerate(policies):
                if policy.done or errors[e]:
                    continue
                try:
                    actions[e] = torch.tensor(
                        policy.act({"q": q[e], "tiles": list(tiles[e])}), device=device
                    )
                    acted.append(e)
                except RuntimeError as error:
                    errors[e] = str(error)
            timing["policy"] += time.monotonic() - tic
            if cameras and steps % every == 0:
                frames = grab()
                if encoders:
                    encode(frames)
                if episodes:
                    pad = poses(on_pad).reshape(n, -1)
                    target = as_numpy(actions)
                    for e in acted:
                        episodes[e].append(
                            state=q[e],
                            action=target[e],
                            env_state=pad[e],
                            **{f"image_{c}": frames[c][e] for c in CAMERAS},
                        )
            tic = time.monotonic()
            with torch.inference_mode():
                env.step(actions)
            timing["step"] += time.monotonic() - tic
            steps += 1
            if steps % 600 == 0:
                phases = ", ".join(p.phase for p in policies)
                print(f"[scripted] {steps * unwrapped.step_dt:5.1f} s: {phases}")
        timing["episode"] = time.monotonic() - start
        for i in range(RESULT_SETTLE_STEPS):
            env.step(actions)
            if encoders and (steps + i + 1) % every == 0:
                encode(grab())
        for encoder in encoders.values():
            encoder.close()

        rack_poses, all_poses = poses(order), poses(on_pad)
        successes = 0
        results = []
        for e in range(n):
            ok, details = tiles_in_rack(list(rack_poses[e]), helper.rack, helper.spec)
            strays = [
                name
                for name, pose in zip(on_pad, all_poses[e])
                if name not in order and helper.rack.holds(pose)
            ]
            ok = ok and not strays
            successes += ok
            results.append(
                {"env": e, "ok": bool(ok), "phase": errors[e] or policies[e].phase}
            )
            gaps = ", ".join(f"{g * 1000:+4.1f}" for g in details["gaps_m"])
            print(
                f"[scripted] env {e}: ok={ok!s:5s} gaps {gaps} mm"
                f"{f'  strays {strays}' if strays else ''}  "
                f"phase={errors[e] or policies[e].phase}"
            )
        wall = time.monotonic() - start
        print(
            f"[scripted] {args.task}: {successes}/{n} in {steps * unwrapped.step_dt:.1f} s "
            f"simulated, {wall:.1f} s wall"
        )
        summary = {"task": args.task, "seed": args.seed, "envs": results}
        if args.video_dir:
            (args.video_dir / "result.json").write_text(json.dumps(summary, indent=2))

        if args.dataset_dir:
            tic = time.monotonic()
            joints = helper.kin.model.actuator_trnid[:, 0]
            joint_range = helper.kin.model.jnt_range[joints].astype(np.float32)
            for e, episode in enumerate(episodes):
                path = args.dataset_dir / f"{task}_seed{args.seed}_env{e:02d}.npz"
                episode.save(
                    path,
                    joint_names=np.array(JOINTS),
                    joint_range=joint_range,
                    tiles=np.array(helper.on_pad),
                    fps=VIDEO_FPS,
                    success=results[e]["ok"],
                    task=INSTRUCTIONS[task],
                )
                results[e]["frames"] = episode.frames
            shutil.rmtree(args.dataset_dir / ".partial")
            timing["save"] = time.monotonic() - tic
            timing["camera_first"] = grab_times[0] if grab_times else 0.0
            timing["camera_median"] = float(np.median(grab_times or [0.0]))
            summary["timing_s"] = {k: round(v, 2) for k, v in timing.items()}
            summary.update(
                num_envs=n,
                control_steps=steps,
                simulated_s=round(steps * unwrapped.step_dt, 2),
                frames=sum(episode.frames for episode in episodes),
            )
            (args.dataset_dir / "timing.json").write_text(json.dumps(summary, indent=2))
        print(
            f"[scripted] timing (s): {json.dumps({k: round(v, 1) for k, v in timing.items()})}"
        )


if __name__ == "__main__":
    main()
