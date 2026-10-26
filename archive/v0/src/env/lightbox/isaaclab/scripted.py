"""Run the Newton examples' scripted policies in the Isaac Lab mahjong tasks.

Each task takes the policy of the example it comes from: pick_place.py's for
the trays, stand_tile.py's for standing the tile up, rack.py's for the
rack and reach.py's for the reach tasks, whose environments each draw their
own target. The policy, its kinematics and the tile and tray sampling are the
example's own: its Episode is built on the scene USD only for them, and never
stepped. Isaac Lab simulates, with whichever physics preset is chosen;
observations are converted to the scene's frame (world minus the
environment's origin), where the policy works. Every environment runs one
episode in lockstep with the others, without the task's terminations; the
task's success check (terminations.py) judges it at the end. E.g., on the
CPU image:

    python -m env.lightbox.isaaclab.scripted --task Mahjong-RackTwo-SO101-v0 \
        --num_envs 4 --device cpu --viz none physics=newton_mjwarp

--task takes the shelved tasks too.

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

--viewport_video_dir, with --viz kit, records the Kit viewport (RTX, aimed at
env_0) at 30 fps with Isaac Lab's VideoRecorder, as <task>_0000.mp4, from
the first step until the episodes end. The recorder holds the frames in
memory until then: about 5 GB per simulated minute at 1280 x 720.

For watching in a visualizer, --start_delay renders for that many seconds
before the policies start, e.g. while the VNC viewer connects, and --hold
keeps rendering after the result, until the window closes. Neither steps the
physics.

--hdf5_file adds the cameras too, and records every environment's episode
with Isaac Lab's own recorders, the successful ones into that HDF5 file and
the failed ones beside it into <name>_failed.hdf5, for
src/data/isaaclab_to_lerobot.py: ActionStateRecorderManagerCfg, with the
cameras' RGB among the policy observations as Isaac Lab's visuomotor tasks
keep them. Each episode has initial_state, taken once the tiles have settled,
and per control step (60 Hz) actions, the ones taken,
obs/{joint_pos,side_cam,gripper_cam}, states, policy_active, false once the
environment's policy is done, and intended_actions, the policy's own before
any noise; and its success from the task's success check. A reach episode
also has target, its index into env_args' instructions, one per tile the task
may name. The file's env_args add the task's instruction (none for
reach_random, whose episodes each have their own), the joint ranges, the
frame rate and the noise's parameters. The recorders hold the
frames in memory until the episodes end: about 110 MB per simulated second
per environment at 640 x 480. Isaac Lab gzips every array as it exports, on
one core at about 70 MB/s; --no-hdf5_compression writes them as they are,
several times faster, in files about five times larger.

--action_noise_std collects DART-style demonstrations (env.lightbox.action_noise):
Ornstein-Uhlenbeck noise of that many radians, correlated over
--action_noise_tau seconds, is added to the arm joints' targets as they are
sent, but not to the gripper's. The datasets keep the policy's own targets as
the action: --dataset_dir's npz episodes, and --hdf5_file's intended_actions,
which src/data/isaaclab_to_lerobot.py takes over actions. The noise has its
own random stream, so a seed lays out the same tiles with or without it.

--randomize turns on domain randomization for the reach tasks
(env.lightbox.domain_randomization), by group: camera (side_cam's pose),
light (the tube's and the room's light) and arm (its start), or all. Each
environment draws its own values once, before its tiles settle, from streams
of its own, so a seed lays out the same tiles either way. The datasets keep
what was drawn: --dataset_dir's npz episodes as randomization_<name> arrays,
--hdf5_file's episodes as randomization, its fields named in env_args, and
result.json per environment.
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
from isaaclab.envs import mdp
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.managers import DatasetExportMode, SceneEntityCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab_rl.entrypoints.common import apply_env_overrides
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import env.lightbox.isaaclab.shelved  # noqa: F401  (registers every task)
from env.lightbox import domain_randomization
from env.lightbox.action_noise import OrnsteinUhlenbeckNoise
from env.lightbox.isaaclab import terminations
from env.lightbox.isaaclab.env_cfg import JOINTS, add_cameras, view_env0_in_kit
from env.lightbox.isaaclab.layout import Layout, read_layout

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

TASKS = sorted(task for task in gym.registry if task.startswith("Mahjong-"))
# The dataset's task strings of the tasks record_rack.py does not record.
INSTRUCTIONS = {
    "tray_round": "Pick up the red dragon tile and place it in the round tray.",
    "tray_rect": "Pick up the red dragon tile and place it in the tray.",
    "stand": "Stand the red dragon tile up on its end, its face toward the arm.",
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


def newton_episode(task: str, layout: Layout):
    """The Newton example's Episode of the task, for its kinematics, sampling
    and policy. Imports pxr: call it after the launch."""
    from env.lightbox.newton.scene import SCENE, Sim, open_scene

    if layout.kind == "tray":
        from env.lightbox.newton.pick_place import PickPlaceEpisode

        assert layout.tray is not None
        stage = open_scene(layout.tray.variant, SCENE)
        return PickPlaceEpisode(stage, Sim(stage))
    if layout.kind == "stand":
        from env.lightbox.newton.stand_tile import SCENE_STAND, StandEpisode

        stage = open_scene(path=SCENE_STAND)
        return StandEpisode(stage, Sim(stage))
    if layout.kind == "reach":
        from env.lightbox.newton.reach import TASKS as REACH_TASKS
        from env.lightbox.newton.reach import ReachEpisode

        scene, key = REACH_TASKS[task.removeprefix("reach_")][:2]
        stage = open_scene(path=scene)
        return ReachEpisode(stage, Sim(stage), key)
    from env.lightbox.newton.rack import TASKS as RACK_TASKS
    from env.lightbox.newton.rack import RackEpisode

    scene, key = RACK_TASKS[task][:2]
    stage = open_scene(path=scene)
    return RackEpisode(stage, Sim(stage), key)


def sample(helper, layout: Layout, rng):
    """One episode's start: a (position, yaw in degrees) per tile on the pad,
    in the layout's order, and the tray's position, if any, or a reach
    task's target, by name."""
    if layout.kind == "reach":
        placements, target = helper.sample(rng)
        return [placements[path] for path in helper.on_pad], target.rsplit("/")[-1]
    if layout.kind == "rack":
        return helper.sample_tiles(rng), None
    tiles = [helper.sample_tile(rng)]
    if layout.tray is None:
        return tiles, None
    tray = np.array(
        [rng.uniform(*layout.tray.x_range), rng.uniform(*layout.tray.y_range)]
    )
    return tiles, np.array([*tray, layout.tray.pose.pos[2]])


def observation(layout: Layout, q, tiles, extra):
    """What the kind's policy observes; tiles in the layout's `order`, and
    extra what sample() drew besides them: the tray's pose or the target."""
    if layout.kind == "rack":
        return {"q": q, "tiles": list(tiles)}
    if layout.kind == "reach":
        return {"q": q, "tile": tiles[layout.order.index(extra)]}
    obs = {"q": q, "tile": tiles[0]}
    if extra is not None:
        obs["tray"] = extra
    return obs


def instruction(task: str, target: str | None = None) -> str:
    """The task's instruction; a reach task's names its target."""
    if target is not None:
        from env.lightbox.newton.reach import instruction as reach_instruction

        return reach_instruction(target)
    from env.lightbox.newton.record_rack import INSTRUCTIONS as RACK

    return INSTRUCTIONS.get(task) or RACK[task]


def joint_range(helper) -> np.ndarray:
    """(6, 2) limits of JOINTS in the Newton example's model, radians."""
    joints = helper.kin.model.actuator_trnid[:, 0]
    return helper.kin.model.jnt_range[joints].astype(np.float32)


def action_noise(std: float, tau: float, dt: float, num_envs: int, seed: int):
    """Noise on the arm joints' targets, none on the gripper's: a gripper
    closing is meant to fall short and squeeze, and noise there drops tiles.
    Its own random stream, so a seed lays out the same tiles with or without
    it."""
    arm = [std] * (len(JOINTS) - 1) + [0.0]
    return OrnsteinUhlenbeckNoise(
        arm, tau, dt, num_envs, rng=np.random.default_rng((seed, 1))
    )


def perturbed(actions: torch.Tensor, noise, envs) -> torch.Tensor:
    """actions with the noise's next step added to those of envs."""
    offsets = torch.zeros_like(actions)
    offsets[envs] = torch.as_tensor(
        noise.step()[envs], dtype=actions.dtype, device=actions.device
    )
    return actions + offsets


def use_newton_renderer(env_cfg) -> None:
    """Render the cameras with Newton's Warp ray tracer, which needs no Kit."""
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    for name in CAMERAS:
        getattr(env_cfg.scene, name).renderer_cfg = NewtonWarpRendererCfg()


def randomization_bounds(stage, env_path: str) -> domain_randomization.Bounds:
    """The ranges the scene stores, on side_cam and the room light, read
    from an environment's prims. Imports pxr: call it after the launch."""
    camera = stage.GetPrimAtPath(f"{env_path}/Env/side_cam").GetCustomDataByKey(
        "camera"
    )
    room = lights(stage, env_path)[1].GetCustomDataByKey("room_light")
    return domain_randomization.Bounds(
        side_cam_shift_m=tuple(camera["position_jitter_m"]),
        side_cam_turn_rad=tuple(camera["rotation_jitter_rad"]),
        room_lux=tuple(room["illuminance_lux_range"]),
        room_cct_k=tuple(room["cct_range_k"]),
    )


def lights(stage, env_path: str):
    """An environment's tube (a RectLight) and room light (a DomeLight)."""
    from pxr import Usd, UsdLux

    tube = room = None
    for prim in Usd.PrimRange(stage.GetPrimAtPath(f"{env_path}/Env")):
        if prim.IsA(UsdLux.RectLight):
            tube = prim
        elif prim.IsA(UsdLux.DomeLight):
            room = prim
    assert tube is not None and room is not None, env_path
    return tube, room


def randomize(scene, drawn: dict, arm_joint_ids) -> None:
    """Apply domain_randomization.draw()'s values to every environment.

    side_cam_shift_m is updated to the shift applied, which may differ in
    sign from the one drawn."""
    import isaaclab.sim as sim_utils
    from isaaclab.utils.math import (
        matrix_from_quat,
        quat_from_euler_xyz,
        quat_mul,
    )
    from pxr import Sdf

    device = scene.device

    def tensor(name):
        return torch.tensor(drawn[name], dtype=torch.float32, device=device)

    if "side_cam_shift_m" in drawn:
        camera = scene["side_cam"]
        pos = camera.data.pos_w.torch.clone()
        quat = camera.data.quat_w_opengl.torch.clone()
        # Shifted along the world's axes, which the light box's are, as the
        # workshop does. The scene's C920 body stays where it is, right behind
        # the camera, which renders black from inside it: a shift back, along
        # the camera's +z, goes forward instead.
        axes = matrix_from_quat(quat)
        local = torch.einsum("nji,nj->ni", axes, tensor("side_cam_shift_m"))
        local[:, 2] = -local[:, 2].abs()
        shift = torch.einsum("nij,nj->ni", axes, local)
        drawn["side_cam_shift_m"] = shift.cpu().numpy().astype(float)
        # Turned about the camera's own axes, as the workshop does.
        turn = tensor("side_cam_turn_rad")
        delta = quat_from_euler_xyz(turn[:, 0], turn[:, 1], turn[:, 2])
        camera.set_world_poses(pos + shift, quat_mul(quat, delta), convention="opengl")
    if "tube_exposure_ev" in drawn:
        stage = sim_utils.get_current_stage()
        tube, room = lights(stage, scene.env_prim_paths[0])
        tube_exposure = tube.GetAttribute("inputs:exposure").Get()
        room_intensity = room.GetAttribute("inputs:intensity").Get()
        room_lux = room.GetCustomDataByKey("room_light")["illuminance_lux"]
        with Sdf.ChangeBlock():
            for e, path in enumerate(scene.env_prim_paths):
                tube, room = lights(stage, path)
                tube.GetAttribute("inputs:exposure").Set(
                    float(tube_exposure + drawn["tube_exposure_ev"][e])
                )
                tube.GetAttribute("inputs:colorTemperature").Set(
                    float(drawn["tube_cct_k"][e])
                )
                room.GetAttribute("inputs:intensity").Set(
                    float(room_intensity * drawn["room_lux"][e] / room_lux)
                )
                room.GetAttribute("inputs:colorTemperature").Set(
                    float(drawn["room_cct_k"][e])
                )
    if "arm_start_rad" in drawn:
        robot = scene["robot"]
        ids = list(arm_joint_ids)
        start = robot.data.joint_pos.torch[:, ids] + tensor("arm_start_rad")
        robot.write_joint_state_to_sim_index(
            position=start,
            velocity=torch.zeros_like(start),
            joint_ids=ids,
            env_ids=torch.arange(scene.num_envs, device=device),
        )


def record_hdf5(env_cfg, task_id: str, path: Path, compression: bool):
    """Record with Isaac Lab's recorders into `path`, the cameras' RGB among
    the policy observations; the runner exports the episodes itself."""
    # The file's env_name, which Isaac Lab's replay and Mimic tools look up.
    env_cfg.env_name = task_id
    policy = env_cfg.observations.policy
    policy.concatenate_terms = False
    for name in CAMERAS:
        setattr(
            policy,
            name,
            ObsTerm(
                func=mdp.image_rgb,
                params={"sensor_cfg": SceneEntityCfg(name), "normalize": False},
            ),
        )
    env_cfg.recorders = ActionStateRecorderManagerCfg()
    env_cfg.recorders.dataset_export_dir_path = str(path.parent)
    env_cfg.recorders.dataset_filename = path.stem
    env_cfg.recorders.dataset_export_mode = (
        DatasetExportMode.EXPORT_SUCCEEDED_FAILED_IN_SEPARATE_FILES
    )
    env_cfg.recorders.dataset_compression = compression


def record_viewport(env_cfg, out_dir, task, max_seconds):
    """Record the Kit viewport for as long as the runner can step, every
    other step for 30 fps; closing the env writes a clip that ends early."""
    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg

    step_dt = env_cfg.sim.dt * env_cfg.decimation
    limit = round((max_seconds or env_cfg.episode_length_s) / step_dt)
    every = max(1, round(1 / (VIDEO_FPS * step_dt)))
    env_cfg.video_recorders = [
        VideoRecorderCfg(
            source="visualizer:kit",
            output_dir=str(out_dir),
            output_filename_prefix=task,
            video_length=SETTLE_STEPS + limit + RESULT_SETTLE_STEPS,
            frame_stride=every,
        )
    ]


def main():
    cast(io.TextIOWrapper, sys.stdout).reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Mahjong-RackTwo-SO101-v0", choices=TASKS)
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_seconds", type=float, default=None)
    parser.add_argument("--video_dir", type=Path, default=None)
    parser.add_argument("--dataset_dir", type=Path, default=None)
    parser.add_argument("--viewport_video_dir", type=Path, default=None)
    parser.add_argument("--start_delay", type=float, default=0.0)
    parser.add_argument("--hold", action="store_true")
    parser.add_argument("--hdf5_file", type=Path, default=None)
    parser.add_argument(
        "--hdf5_compression", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--action_noise_std",
        type=float,
        default=0.0,
        help="radians on each arm joint's target; 0 for none",
    )
    parser.add_argument(
        "--action_noise_tau",
        type=float,
        default=0.5,
        help="the noise's correlation time, seconds",
    )
    parser.add_argument(
        "--randomize",
        default="",
        help="domain randomization, reach tasks only: groups of "
        f"{','.join(domain_randomization.GROUPS)}, comma-separated, or all; "
        "none by default",
    )
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    add_launcher_args(parser)
    parser.set_defaults(device=None, visualizer=["none"])
    args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
    sys.argv = [sys.argv[0]] + hydra_args

    launch_start = time.monotonic()
    env_cfg, _ = resolve_task_config(args.task, "")
    apply_env_overrides(args, env_cfg)
    if "kit" in (args.visualizer or []):
        view_env0_in_kit(env_cfg)
    task, max_seconds = env_cfg.task, env_cfg.episode_length_s
    layout = read_layout(task)
    asked = {g for g in args.randomize.split(",") if g}
    if asked - {*domain_randomization.GROUPS, "all"}:
        parser.error(f"--randomize takes {domain_randomization.GROUPS} or all")
    groups = tuple(
        g for g in domain_randomization.GROUPS if g in asked or "all" in asked
    )
    if groups and layout.kind != "reach":
        parser.error("--randomize is set up for the reach tasks only")
    if "camera" in groups and not (
        args.video_dir or args.dataset_dir or args.hdf5_file
    ):
        parser.error(
            "--randomize camera needs --video_dir, --dataset_dir or --hdf5_file"
        )
    on_newton = type(env_cfg.sim.physics).__name__.startswith("Newton")
    if "light" in groups and on_newton:
        # Kit-less, only env_0 is on the USD stage, and Newton's ray tracer
        # renders without the scene's UsdLux lights anyway.
        print("[scripted] --randomize light: Newton renders no scene lights; skipped")
        groups = tuple(g for g in groups if g != "light")
    # The runner ends and judges the episodes itself.
    env_cfg.terminations.time_out = None
    env_cfg.terminations.success = None
    env_cfg.terminations.failure = None
    # The Kit launcher needs a device; take the one the config resolved.
    args.device = env_cfg.sim.device
    if args.video_dir or args.dataset_dir or args.hdf5_file:
        add_cameras(env_cfg)
        # RTX needs Kit; on Newton, as on the CPU image, Newton's ray tracer.
        if on_newton:
            use_newton_renderer(env_cfg)
        else:
            args.enable_cameras = True
    if args.hdf5_file:
        record_hdf5(env_cfg, args.task, args.hdf5_file, args.hdf5_compression)
    if args.viewport_video_dir:
        if "kit" not in (args.visualizer or []):
            parser.error("--viewport_video_dir needs --viz kit")
        record_viewport(env_cfg, args.viewport_video_dir, args.task, args.max_seconds)
        # Kit renders black frames for the recorder without it when headless.
        args.enable_cameras = True
    with (
        launch_simulation(env_cfg, args),
        contextlib.closing(
            cast("ManagerBasedRLEnv", gym.make(args.task, cfg=env_cfg))
        ) as env,
    ):
        # After the launch: in Kit, pxr and friends come with the app.
        from env.lightbox.newton.scene import yaw_quat as yaw_quat_xyzw

        # Kinematics, sampling and the policy; never stepped.
        helper = newton_episode(task, layout)

        unwrapped = env.unwrapped
        scene, device = unwrapped.scene, unwrapped.device
        n = scene.num_envs
        robot = scene["robot"]
        joint_ids, _ = robot.find_joints(list(JOINTS), preserve_order=True)
        on_pad = [f"tile_{name}" for name in layout.tiles]
        order = [f"tile_{name}" for name in layout.order]
        origins = as_numpy(scene.env_origins)
        env_ids = torch.arange(n, device=device)

        def write_poses(name, poses):
            """Teleport an entity to (num_envs, 7) poses in the scene frame."""
            poses = np.array(poses, dtype=float)
            poses[:, :3] += origins
            scene[name].write_root_pose_to_sim_index(
                root_pose=torch.tensor(poses, dtype=torch.float32, device=device),
                env_ids=env_ids,
            )
            scene[name].write_root_velocity_to_sim_index(
                root_velocity=torch.zeros(n, 6, device=device), env_ids=env_ids
            )

        rng = np.random.default_rng(args.seed)
        starts = [sample(helper, layout, rng) for _ in range(n)]
        env.reset()
        for i, name in enumerate(on_pad):
            write_poses(
                name,
                [[*tiles[i][0], *yaw_quat_xyzw(tiles[i][1])] for tiles, _ in starts],
            )
        # The tray is kinematic: it stays where it is put, so the policy is
        # handed where that was.
        trays = None
        if layout.tray is not None:
            trays = [np.array([*tray, *layout.tray.pose.rot]) for _, tray in starts]
            write_poses("tray", trays)
        targets = [t for _, t in starts] if layout.kind == "reach" else None
        extras = trays or targets
        drawn = {}
        if groups:
            import isaaclab.sim as sim_utils

            bounds = randomization_bounds(
                sim_utils.get_current_stage(), scene.env_prim_paths[0]
            )
            drawn = domain_randomization.draw(groups, bounds, n, args.seed)
            randomize(scene, drawn, joint_ids[:5])
            for e in range(n):
                values = "  ".join(
                    f"{k} {np.round(v[e], 3).tolist()}" for k, v in drawn.items()
                )
                print(f"[scripted] env {e} randomization: {values}")
        hold = torch.tensor(
            as_numpy(robot.data.joint_pos)[:, joint_ids],
            dtype=torch.float32,
            device=device,
        )
        for _ in range(SETTLE_STEPS):
            env.step(hold)
        if targets is not None:
            target_ids = [layout.targets.index(t) for t in targets]
            terminations.begin_reach(unwrapped, target_ids)

        recorder = unwrapped.recorder_manager if args.hdf5_file else None
        if recorder is not None:
            instructions = [instruction(task, t) for t in layout.targets]
            task_string: str | None
            if layout.kind != "reach":
                task_string = instruction(task)
            else:
                # reach_random's episodes each name their own target.
                task_string = instructions[0] if len(instructions) == 1 else None
            meta = {
                "sim_args": {
                    "dt": env_cfg.sim.dt,
                    "decimation": env_cfg.decimation,
                    "num_envs": n,
                },
                "task": task_string,
                "seed": args.seed,
                "fps": VIDEO_FPS,
                "joint_names": list(JOINTS),
                "joint_range": joint_range(helper).tolist(),
                "cameras": list(CAMERAS),
                "action_noise": {
                    "std_rad": args.action_noise_std,
                    "tau_s": args.action_noise_tau,
                },
                # Each episode's randomization holds these fields, in order.
                "randomization": {
                    "groups": list(groups),
                    "fields": {k: int(np.prod(v.shape[1:])) for k, v in drawn.items()},
                },
            }
            # The recorders take the file's env_args from the config's hook.
            unwrapped.cfg.get_ep_meta = lambda: meta
            # The episodes start once the tiles are laid and settled.
            recorder.reset()
            recorder.add_to_episodes("initial_state", scene.get_state(is_relative=True))
            if drawn:
                recorder.add_to_episodes(
                    "randomization",
                    torch.tensor(
                        np.concatenate(
                            [v.reshape(n, -1) for v in drawn.values()], axis=1
                        ),
                        dtype=torch.float32,
                        device=device,
                    ),
                )
            if targets is not None:
                meta["instructions"] = instructions
                recorder.add_to_episodes(
                    "target",
                    torch.tensor(target_ids, device=device).reshape(n, 1),
                )

        def record_step(envs):
            """Mark, for the step about to be taken, which policies act, and
            the actions they intend, before any noise."""
            if recorder is not None:
                active = torch.zeros(n, 1, dtype=torch.bool, device=device)
                active[envs] = True
                recorder.add_to_episodes("policy_active", active)
                recorder.add_to_episodes("intended_actions", actions.clone())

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

        # env_state: the tiles on the pad, then the tray, if any.
        tracked = on_pad + (["tray"] if trays is not None else [])
        episodes = []
        if args.dataset_dir:
            width, height = scene[CAMERAS[0]].cfg.width, scene[CAMERAS[0]].cfg.height
            frame_shapes = {
                "state": ((len(JOINTS),), np.float32),
                "action": ((len(JOINTS),), np.float32),
                "env_state": ((7 * len(tracked),), np.float32),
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
            """Per environment, the entities' poses in the scene frame (x, y,
            z, qx, qy, qz, qw), as the policy observes them."""
            out = np.stack([as_numpy(scene[t].data.root_pose_w) for t in names], axis=1)
            out[:, :, :3] -= origins[:, None, :]
            return out

        sim = unwrapped.sim
        until = time.monotonic() + args.start_delay
        while time.monotonic() < until:
            sim.render()

        policies = [helper.make_policy() for _ in range(n)]
        errors: list[str | None] = [None] * n
        noise = None
        if args.action_noise_std > 0:
            noise = action_noise(
                args.action_noise_std,
                args.action_noise_tau,
                unwrapped.step_dt,
                n,
                args.seed,
            )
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
                    obs = observation(
                        layout, q[e], tiles[e], None if extras is None else extras[e]
                    )
                    actions[e] = torch.tensor(policy.act(obs), device=device)
                    acted.append(e)
                except RuntimeError as error:
                    errors[e] = str(error)
            timing["policy"] += time.monotonic() - tic
            if cameras and steps % every == 0:
                frames = grab()
                if encoders:
                    encode(frames)
                if episodes:
                    pad = poses(tracked).reshape(n, -1)
                    target = as_numpy(actions)
                    for e in acted:
                        episodes[e].append(
                            state=q[e],
                            action=target[e],
                            env_state=pad[e],
                            **{f"image_{c}": frames[c][e] for c in CAMERAS},
                        )
            record_step(acted)
            taken = actions if noise is None else perturbed(actions, noise, acted)
            tic = time.monotonic()
            with torch.inference_mode():
                env.step(taken)
            timing["step"] += time.monotonic() - tic
            steps += 1
            if steps % 600 == 0:
                phases = ", ".join(p.phase for p in policies)
                print(f"[scripted] {steps * unwrapped.step_dt:5.1f} s: {phases}")
        timing["episode"] = time.monotonic() - start
        for i in range(RESULT_SETTLE_STEPS):
            record_step([])
            env.step(actions)
            if encoders and (steps + i + 1) % every == 0:
                encode(grab())
        for encoder in encoders.values():
            encoder.close()

        ok, measured_t = terminations.check(unwrapped, task)
        passed = ok.cpu().tolist()
        details = {k: v.cpu().numpy() for k, v in measured_t.items()}
        successes = sum(passed)
        results = []
        for e in range(n):
            results.append(
                {
                    "env": e,
                    "ok": passed[e],
                    "phase": errors[e] or policies[e].phase,
                    **{k: v[e].tolist() for k, v in drawn.items()},
                }
            )
            measured = "  ".join(
                f"{k} {(np.round(v[e], 4) if v.dtype.kind == 'f' else v[e]).tolist()}"
                for k, v in details.items()
            )
            print(
                f"[scripted] env {e}: ok={passed[e]!s:5s} {measured}  "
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

        if recorder is not None:
            tic = time.monotonic()
            recorder.set_success_to_episodes(None, ok.reshape(n, 1))
            recorder.export_episodes()
            print(
                f"[scripted] {n} episodes in {args.hdf5_file} "
                f"({time.monotonic() - tic:.1f} s to export)"
            )

        if args.dataset_dir:
            tic = time.monotonic()
            for e, episode in enumerate(episodes):
                path = args.dataset_dir / f"{task}_seed{args.seed}_env{e:02d}.npz"
                episode.save(
                    path,
                    joint_names=np.array(JOINTS),
                    joint_range=joint_range(helper),
                    tiles=np.array(tracked),
                    fps=VIDEO_FPS,
                    success=results[e]["ok"],
                    task=instruction(task, None if targets is None else targets[e]),
                    **{f"randomization_{k}": v[e] for k, v in drawn.items()},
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
        while args.hold and sim.is_headless_or_exist_active_visualizer():
            sim.render()


if __name__ == "__main__":
    main()
