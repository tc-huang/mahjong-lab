"""Record the reach tasks' LeRobot datasets with the scripted policy: one
dataset per number of tiles, of --episodes successful episodes; or, with
--task tray, the tray task's, Tray7TwosFaces, into tray07_twos, and with
--task stand the stand task's, Stand7TwosFaces, into stand07_twos; --faces
red picks Tray1RedFaces or Stand1RedFaces instead.

Runs in Isaac Lab's environment, e.g. on the GPU pod:

    python -m env.mahjong.tools.record --num-tiles 1 5 --episodes 1000 \
        --envs 20 --root dataset/mahjong_v1 \
        --physics isaacsim_physx --device cuda:0

Each number of tiles N records in chunks of --chunk successful episodes, each
chunk from an env of its own seeded with --seed plus the chunk's index, as an
env's episodes restart their count; every N draws from the same seeds. A
chunk is an HDF5 file, <out>/reach<NN>/seed<S>.hdf5, laid out as recording.py
says, its failed episodes beside it in seed<S>_failed.hdf5. Each chunk
records in a process of its own, which starts the simulation anew: under
one Kit session, PhysX did not give a closed env's GPU memory back, and the
second chunk of 40 tray envs ran out of it. Once a chunk is recorded, the
repository's uv environment appends it to the dataset at <root>/reach<NN>
with src/data/isaaclab_to_lerobot.py, as LeRobot does not install into
Isaac Lab's, while the next chunk records; the converted file is deleted as
soon as the conversion ends, so the disk holds two chunks' files at most.
Without --root, the files are kept and nothing converted.

--parallel records that many chunks at once, each process planning while
the others step: planning stops a process's simulation, on the CPU, and
took about as long as stepping on the pod. The disk then holds up to
--parallel chunks' files being recorded, one recorded and waiting, and one
being converted: on the pod's 150 GB, with Isaac Lab and the uv cache
taking 57 GB, two tray processes filled it with chunks of 50 episodes,
22 GB each; chunks of 25 fit.

Rerun the same command to resume: each dataset's count of episodes tells
which chunks are done. A chunk cut short by a crash is not recorded again
but skipped, with its seed, so no episode is recorded twice.

--start-offset-deg starts each episode's arm off its rest pose by up to
that much per joint; --perturb pushes the arm off each hover and back,
labeling the steps with the goals the demonstration intends
(scripted.perturbation): the reach policy's one hover, the tray policy's
over the tile and over the pocket. --detour, the tray task's, approaches
the hovers off them at times and comes back through them without a stop,
every step labeled with the goal the servos were sent
(scripted.tray_policy). --vary, the tray task's, draws each pick's grasp,
hover and descent speed and never stops between moves; --arm-shift-mm and
--arm-turn-deg move the arm's base off where layout.json puts it, per
episode, by Isaac Lab's domain randomization (the tray env's
arm_pose_range), --cam-shift-mm and --cam-turn-deg front_cam off the
scene's pose (front_cam_jitter), and --tray-shift-mm and --tray-turn-deg
the tray off layout.json's (tray_pose_range). --start-still, the tray task's, holds the arm still where
each episode starts it for --skip-frames steps before the first move, so
the dataset's first frame is the arm at its start with the last episode's
tiles gone from RTX's antialiasing, and the move starts on the next
(scripted.tray_policy). --target-radius lays the
tray task's targets out only that far from the pan axis, short of where the
arm grasps (grasp.json). The stand task takes --detour, --vary,
--start-still and --target-radius, which its policy applies to the first
pick off the pad (scripted.stand_policy), and records that pick's plan/
fields as the tray task's. The files' env_args record them.

Each task is a Task in TASKS: its registered tasks, the options it takes,
its env's config and how its policy runs and records its plans; a new task
is one more entry there and in --task's choices.

Prints, per chunk, where its wall time went: starting its process,
building the env, planning, stepping (simulating, rendering and exporting),
and waiting for the previous chunk's conversion. Exits with 1 if a dataset
falls short.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from env.mahjong.layout import read_grasp, read_layout
from env.mahjong.tasks.rack.config.so101 import TASKS as RACK_TASKS
from env.mahjong.tasks.rack.config.so101 import task_id as rack_task_id
from env.mahjong.tasks.reach.spec import FACE_SETS, MAX_TILES
from env.mahjong.tasks.stand.config.so101 import TASKS as STAND_TASKS
from env.mahjong.tasks.stand.config.so101 import task_id as stand_task_id
from env.mahjong.tasks.tray.config.so101 import TASKS as TRAY_TASKS
from env.mahjong.tasks.tray.config.so101 import task_id as tray_task_id
from env.mahjong.tools.runtime import PHYSICS, reach_cfg, session, task_cfg

ROOT = Path(__file__).resolve().parents[4]
UV = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
MAX_FAILED_FRACTION = 0.1
"""Of a chunk's episodes, the failures that stop the run: the policy
succeeds in every acceptance episode, so more means something broke."""


@dataclass(frozen=True)
class Chunk:
    index: int
    seed: int
    episodes: int
    """Successful episodes to record."""


def chunks(done: int, episodes: int, size: int, seed: int) -> list[Chunk]:
    """The chunks left once a dataset holds done of its episodes. Chunks
    before ceil(done / size) are done or were cut short, and are skipped."""
    left = []
    index = math.ceil(done / size)
    remaining = episodes - done
    while remaining > 0:
        left.append(Chunk(index, seed + index, min(size, remaining)))
        remaining -= size
        index += 1
    return left


def dataset_name(num_tiles: int, faces: str | None, task: str = "reach") -> str:
    """reach<NN>, or reach<NN>_<set> for a set in FACE_SETS; <task><NN>_<set>
    for another task: tray07_twos, stand01_red."""
    return f"{task}{num_tiles:02d}" + ("" if faces is None else f"_{faces}")


def dataset_episodes(root: Path) -> int:
    info = root / "meta" / "info.json"
    return json.loads(info.read_text())["total_episodes"] if info.exists() else 0


@dataclass
class Recorded:
    succeeded: int = 0
    failed: int = 0
    build_s: float = 0.0
    planning_s: float = 0.0
    stepping_s: float = 0.0


@dataclass(frozen=True)
class Options:
    """How the demonstrations are made and varied: record.py's flags, each
    but the start offset taken only by the tasks whose Task names it."""

    start_offset_deg: float = 0.0
    perturb: bool = False
    target_radius: float | None = None
    detour: bool = False
    vary: bool = False
    arm_shift_m: float = 0.0
    arm_turn_rad: float = 0.0
    start_still_steps: int = 0
    cam_shift_m: float = 0.0
    cam_turn_rad: float = 0.0
    tray_shift_m: float = 0.0
    tray_turn_rad: float = 0.0


FLAGS = {
    "perturb": "--perturb",
    "target_radius": "--target-radius",
    "detour": "--detour",
    "vary": "--vary",
    "arm_shift_m": "--arm-shift-mm",
    "arm_turn_rad": "--arm-turn-deg",
    "start_still_steps": "--start-still",
    "cam_shift_m": "--cam-shift-mm",
    "cam_turn_rad": "--cam-turn-deg",
    "tray_shift_m": "--tray-shift-mm",
    "tray_turn_rad": "--tray-turn-deg",
}
"""The flag setting each of Options' fields but the start offset, which
every task takes."""


@dataclass(frozen=True)
class Task:
    """A task record.py records."""

    registered: tuple[tuple[int, str | None], ...] | None
    """(tiles, face set) of each of its registered tasks, which --faces
    picks among, the first's set if none; None for the reach tasks, which
    take any number of tiles."""
    takes: frozenset[str]
    """The fields of Options it takes, but the start offset."""
    cfg: Callable[..., Any]
    """(num_tiles, faces, options, num_envs=, physics=, device=, seed=):
    its env's config."""
    run: Callable[..., tuple[Iterator[Any], Callable[[list[int]], None]]]
    """(env, layout, physics, options): describes the env's files; then
    its policy's rollout, scripted.rollout.Step after Step, and what adds
    to their episodes the plans of the environments a step began."""


def reach_task_cfg(num_tiles: int, faces: str | None, o: Options, **kwargs):
    return reach_cfg(
        num_tiles, faces=faces, start_offset_deg=o.start_offset_deg, **kwargs
    )


def run_reach(env, layout, physics: str, o: Options):
    from env.mahjong.recording import describe_files, record_plans
    from env.mahjong.scripted import bridge
    from env.mahjong.scripted.rollout import rollout

    describe_files(env, physics, o.perturb)
    policy = bridge.make_policy(env, layout, o.perturb)
    return rollout(env, layout, policy), lambda ids: record_plans(env, policy, ids)


def tray_task_cfg(num_tiles: int, faces: str | None, o: Options, **kwargs):
    cfg = task_cfg(
        tray_task_id(num_tiles, faces),
        start_offset_deg=o.start_offset_deg,
        arm_shift_m=o.arm_shift_m,
        arm_turn_rad=o.arm_turn_rad,
        vary=o.vary,
        cam_shift_m=o.cam_shift_m,
        cam_turn_rad=o.cam_turn_rad,
        tray_shift_m=o.tray_shift_m,
        tray_turn_rad=o.tray_turn_rad,
        **kwargs,
    )
    cfg.target_radius_m = o.target_radius
    return cfg


def run_tray(env, layout, physics: str, o: Options):
    from env.mahjong.recording import describe_files, record_tray_plans
    from env.mahjong.scripted import tray_bridge
    from env.mahjong.tasks.tray.instruction import instruction
    from env.mahjong.tasks.tray.sampling import target_radius
    from env.mahjong.tasks.tray.spec import tray_spec

    cfg = env.cfg
    spec = tray_spec(cfg.num_tiles, cfg.faces)
    if o.target_radius is not None:
        spec = replace(spec, target_radius_m=o.target_radius)
    describe_files(
        env,
        physics,
        o.perturb,
        instruction,
        {
            "target_radius_m": target_radius(spec, read_grasp()),
            "detour": o.detour,
            "vary": o.vary,
            "arm_pose_range": cfg.arm_pose_range,
            "front_cam_jitter": cfg.front_cam_jitter,
            "tray_pose_range": cfg.tray_pose_range,
            "start_still_steps": o.start_still_steps,
        },
    )
    policy = tray_bridge.make_policy(
        env, layout, o.perturb, o.detour, o.vary, o.start_still_steps
    )
    steps = tray_bridge.rollout(env, layout, policy)
    return steps, lambda ids: record_tray_plans(env, policy, ids)


def stand_task_cfg(num_tiles: int, faces: str | None, o: Options, **kwargs):
    cfg = task_cfg(
        stand_task_id(num_tiles, faces),
        start_offset_deg=o.start_offset_deg,
        vary=o.vary,
        **kwargs,
    )
    cfg.target_radius_m = o.target_radius
    return cfg


def run_stand(env, layout, physics: str, o: Options):
    from env.mahjong.recording import describe_files, record_stand_plans
    from env.mahjong.scripted import stand_bridge
    from env.mahjong.tasks.stand.instruction import instruction
    from env.mahjong.tasks.stand.sampling import target_radius
    from env.mahjong.tasks.stand.spec import stand_spec

    spec = stand_spec(env.cfg.num_tiles, env.cfg.faces)
    if o.target_radius is not None:
        spec = replace(spec, target_radius_m=o.target_radius)
    describe_files(
        env,
        physics,
        False,
        instruction,
        {
            "target_radius_m": target_radius(spec, read_grasp()),
            "detour": o.detour,
            "vary": o.vary,
            "start_still_steps": o.start_still_steps,
        },
    )
    policy = stand_bridge.make_policy(
        env, layout, o.detour, o.vary, o.start_still_steps
    )
    steps = stand_bridge.rollout(env, layout, policy)
    return steps, lambda ids: record_stand_plans(env, policy, ids)


def rack_task_cfg(kind: str) -> Callable[..., Any]:
    """The config of kind's rack task, "Rack" or "StandRack"."""

    def cfg(num_tiles: int, faces: str | None, o: Options, **kwargs):
        made = task_cfg(
            rack_task_id(kind, num_tiles, faces),
            start_offset_deg=o.start_offset_deg,
            vary=o.vary,
            **kwargs,
        )
        made.target_radius_m = o.target_radius
        return made

    return cfg


def run_rack(env, layout, physics: str, o: Options):
    from env.mahjong.recording import (
        describe_files,
        record_rack_plans,
        record_stand_plans,
    )
    from env.mahjong.scripted import rack_bridge
    from env.mahjong.tasks.rack.instruction import instruction
    from env.mahjong.tasks.rack.spec import rack_spec
    from env.mahjong.tasks.stand.sampling import target_radius

    cfg = env.cfg
    spec = rack_spec(cfg.num_tiles, cfg.faces, cfg.start_standing)
    if o.target_radius is not None:
        spec = replace(spec, target_radius_m=o.target_radius)
    describe_files(
        env,
        physics,
        False,
        instruction,
        {
            "target_radius_m": target_radius(spec, read_grasp()),
            "start_standing": cfg.start_standing,
            "detour": o.detour,
            "vary": o.vary,
            "start_still_steps": o.start_still_steps,
        },
    )
    policy = rack_bridge.make_policy(
        env, layout, cfg.start_standing, o.detour, o.vary, o.start_still_steps
    )
    steps = rack_bridge.rollout(env, layout, policy)
    plans = record_rack_plans if cfg.start_standing else record_stand_plans
    return steps, lambda ids: plans(env, policy, ids)


TASKS = {
    "reach": Task(None, frozenset({"perturb"}), reach_task_cfg, run_reach),
    "tray": Task(TRAY_TASKS, frozenset(FLAGS), tray_task_cfg, run_tray),
    "stand": Task(
        STAND_TASKS,
        frozenset({"target_radius", "detour", "vary", "start_still_steps"}),
        stand_task_cfg,
        run_stand,
    ),
    **{
        name: Task(
            tuple((n, faces) for k, n, faces in RACK_TASKS if k == kind),
            frozenset({"target_radius", "detour", "vary", "start_still_steps"}),
            rack_task_cfg(kind),
            run_rack,
        )
        for name, kind in (("rack", "Rack"), ("stand_rack", "StandRack"))
    },
}
"""The tasks --task names."""


def record(
    num_tiles: int,
    chunk: Chunk,
    path: Path,
    envs: int,
    physics: str,
    device: str,
    faces: str | None = None,
    task: str = "reach",
    options: Options | None = None,
) -> Recorded:
    """Record chunk's episodes into path, made as options say, none
    varied if None."""
    options = options or Options()
    # The policy's Newton imports pxr, which must wait for the session's Kit.
    from isaaclab.envs import ManagerBasedRLEnv

    from env.mahjong.recording import recorder_cfg

    start = time.perf_counter()
    cfg = TASKS[task].cfg(
        num_tiles,
        faces,
        options,
        num_envs=envs,
        physics=physics,
        device=device,
        seed=chunk.seed,
    )
    cfg.recorders = recorder_cfg(path)
    env = ManagerBasedRLEnv(cfg)
    try:
        steps, record_plans = TASKS[task].run(env, read_layout(), physics, options)
        result = Recorded(build_s=time.perf_counter() - start)
        recorder = env.recorder_manager
        max_failed = math.ceil(MAX_FAILED_FRACTION * chunk.episodes)
        start = time.perf_counter()
        for step in steps:
            result.planning_s += step.planning_s
            record_plans(step.planned)
            result.succeeded = recorder.exported_successful_episode_count
            result.failed = recorder.exported_failed_episode_count
            if result.failed > max_failed:
                raise RuntimeError(
                    f"{result.failed} episodes failed in {path}; see "
                    f"{path.stem}_failed.hdf5"
                )
            if result.succeeded >= chunk.episodes:
                break
        result.stepping_s = time.perf_counter() - start - result.planning_s
    finally:
        # Isaac Lab closes the files only once the recorder is collected,
        # which Kit's references put off; the conversion needs them closed.
        env.recorder_manager.close()
        env.close()
    if not result.failed:
        path.with_name(f"{path.stem}_failed.hdf5").unlink(missing_ok=True)
    return result


def result_path(path: Path) -> Path:
    """Where the process recording into path writes what it recorded."""
    return path.with_name(f"{path.stem}_result.json")


class Recording:
    """Recording a chunk of the dataset with n tiles into path, in a process
    of its own run with this one's arguments, argv, in the background."""

    def __init__(self, argv: list[str], n: int, chunk: Chunk, path: Path):
        self.chunk, self.path = chunk, path
        self.result = result_path(path)
        self.result.unlink(missing_ok=True)
        self.start = time.perf_counter()
        # fmt: off
        self.process = subprocess.Popen(
            [
                sys.executable, "-m", "env.mahjong.tools.record", *argv,
                "--num-tiles", str(n),
                "--only", str(chunk.index), str(chunk.seed), str(chunk.episodes),
            ]
        )
        # fmt: on

    def wait(self) -> tuple[Recorded, float]:
        """Wait for it to finish; what it recorded, and how long the process
        took [s]."""
        if self.process.wait():
            raise subprocess.CalledProcessError(
                self.process.returncode, self.process.args
            )
        # Kit's shutdown ends the process with 0 whatever went before it.
        if not self.result.exists():
            raise RuntimeError(f"recording {self.path} ended without its result")
        recorded = Recorded(**json.loads(self.result.read_text()))
        self.result.unlink()
        return recorded, time.perf_counter() - self.start


class Conversion:
    """Appending a file's successful episodes to a dataset, in the
    repository's uv environment, in the background, then deleting it."""

    def __init__(
        self,
        path: Path,
        root: Path,
        repo_id: str,
        max_episodes: int,
        skip: int,
        include_failed: bool = False,
    ):
        self.path = path
        # fmt: off
        self.process = subprocess.Popen(
            [
                UV, "run", "--frozen", "--no-dev", "python",
                "-m", "data.isaaclab_to_lerobot", str(path),
                "--repo-id", repo_id, "--root", str(root),
                "--max-episodes", str(max_episodes),
                "--skip-frames", str(skip),
                *(["--include-failed"] if include_failed else []),
            ],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        )
        # fmt: on
        self.deleting = threading.Thread(target=self._delete)
        self.deleting.start()

    def _delete(self) -> None:
        if self.process.wait() == 0:
            self.path.unlink()

    def wait(self) -> float:
        """Wait for it to finish; returns how long it waited [s]."""
        start = time.perf_counter()
        self.deleting.join()
        if self.process.returncode:
            raise subprocess.CalledProcessError(
                self.process.returncode, self.process.args
            )
        return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--num-tiles", type=int, nargs="+", default=list(range(1, MAX_TILES + 1))
    )
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--chunk", type=int, default=100)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "dataset/mahjong_v1_hdf5")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--physics", choices=PHYSICS, default="newton_mjwarp")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--faces",
        choices=FACE_SETS,
        default=None,
        help="lay out one tile of each face of this set, into reach<NN>_<set>",
    )
    parser.add_argument("--start-offset-deg", type=float, default=0.0)
    parser.add_argument("--perturb", action="store_true")
    parser.add_argument(
        "--detour",
        action="store_true",
        help="tray, stand: approach the hovers off them at times, back through them",
    )
    parser.add_argument(
        "--vary",
        action="store_true",
        help="tray, stand: draw each pick's grasp, hover and speed; never stop",
    )
    parser.add_argument(
        "--arm-shift-mm",
        type=float,
        default=0.0,
        help="tray only: move the arm's base up to this far along each axis",
    )
    parser.add_argument(
        "--arm-turn-deg",
        type=float,
        default=0.0,
        help="tray only: turn the arm's base up to this far about the vertical",
    )
    parser.add_argument(
        "--cam-shift-mm",
        type=float,
        default=0.0,
        help="tray only: move front_cam up to this far along each axis",
    )
    parser.add_argument(
        "--cam-turn-deg",
        type=float,
        default=0.0,
        help="tray only: turn front_cam up to this far about each of its axes",
    )
    parser.add_argument(
        "--tray-shift-mm",
        type=float,
        default=0.0,
        help="tray only: move the tray up to this far along x and y",
    )
    parser.add_argument(
        "--tray-turn-deg",
        type=float,
        default=0.0,
        help="tray only: turn the tray up to this far about the vertical",
    )
    parser.add_argument(
        "--start-still",
        action="store_true",
        help="tray, stand: hold the arm still for --skip-frames steps first",
    )
    parser.add_argument("--task", choices=TASKS, default="reach")
    parser.add_argument(
        "--target-radius",
        type=float,
        default=None,
        help="tray, stand: lay targets out to this far from the pan axis [m]",
    )
    parser.add_argument(
        "--skip-frames",
        type=int,
        default=0,
        help="frames dropped at each episode's start when converting",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="chunks recorded at once, each in a process of its own",
    )
    # A chunk's index, seed and episodes, for the process recording it.
    parser.add_argument("--only", type=int, nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    task = TASKS[args.task]
    if task.registered is not None:
        # The face set picks the task, the first registered's if none.
        faces = args.faces or task.registered[0][1]
        tiles = [n for n, f in task.registered if f == faces]
        if not tiles:
            parser.error(f"no {args.task} task lays out the {faces} set")
        args.num_tiles, args.faces = tiles, faces
    options = Options(
        start_offset_deg=args.start_offset_deg,
        perturb=args.perturb,
        target_radius=args.target_radius,
        detour=args.detour,
        vary=args.vary,
        arm_shift_m=args.arm_shift_mm / 1000,
        arm_turn_rad=math.radians(args.arm_turn_deg),
        start_still_steps=args.skip_frames if args.start_still else 0,
        cam_shift_m=args.cam_shift_mm / 1000,
        cam_turn_rad=math.radians(args.cam_turn_deg),
        tray_shift_m=args.tray_shift_mm / 1000,
        tray_turn_rad=math.radians(args.tray_turn_deg),
    )
    given = [
        flag
        for name, flag in FLAGS.items()
        if name not in task.takes
        and (
            args.start_still
            if name == "start_still_steps"
            else getattr(options, name) != getattr(Options(), name)
        )
    ]
    if given:
        parser.error(f"the {args.task} task does not take {', '.join(given)}")
    if args.start_still and not args.skip_frames:
        parser.error("--start-still holds the arm for --skip-frames steps: give some")
    if args.perturb and args.detour:
        parser.error("--perturb and --detour are either-or")
    if args.perturb and args.vary:
        parser.error("--perturb and --vary are either-or")
    out = args.out.resolve()
    datasets = args.root.resolve() if args.root else None

    if args.only is not None:
        (n,) = args.num_tiles
        index, seed, episodes = args.only
        path = out / dataset_name(n, args.faces, args.task) / f"seed{seed}.hdf5"
        with session(args.physics, args.device):
            r = record(
                n,
                Chunk(index, seed, episodes),
                path,
                args.envs,
                args.physics,
                args.device,
                args.faces,
                args.task,
                options,
            )
            result_path(path).write_text(json.dumps(asdict(r)))
        return

    conversion: Conversion | None = None
    running: deque[Recording] = deque()

    def finish(name: str, root: Path | None) -> None:
        nonlocal conversion
        recording = running.popleft()
        r, wall_s = recording.wait()
        chunk, path = recording.chunk, recording.path
        size = path.stat().st_size / 1e9
        waiting_s = conversion.wait() if conversion else 0.0
        if root is not None:
            repo_id = f"local/{root.parent.name}_{name}"
            conversion = Conversion(
                path, root, repo_id, args.episodes, args.skip_frames
            )
        start_s = wall_s - r.build_s - r.planning_s - r.stepping_s
        print(
            f"[record] {name} chunk {chunk.index} seed {chunk.seed}: "
            f"{r.succeeded} succeeded, {r.failed} failed, {size:.1f} GB; "
            f"start {start_s:.0f} s, build {r.build_s:.0f} s, "
            f"planning {r.planning_s:.0f} s, stepping {r.stepping_s:.0f} s, "
            f"waiting {waiting_s:.0f} s",
            flush=True,
        )

    try:
        for n in args.num_tiles:
            name = dataset_name(n, args.faces, args.task)
            root = datasets / name if datasets else None
            done = dataset_episodes(root) if root else 0
            for chunk in chunks(done, args.episodes, args.chunk, args.seed):
                path = out / name / f"seed{chunk.seed}.hdf5"
                running.append(Recording(sys.argv[1:], n, chunk, path))
                if len(running) == args.parallel:
                    finish(name, root)
            while running:
                finish(name, root)
    finally:
        for recording in running:
            recording.process.kill()
    if conversion is not None:
        conversion.wait()
    if datasets is not None and short_of(datasets, args):
        sys.exit(1)


def short_of(datasets: Path, args: argparse.Namespace) -> bool:
    """Print each dataset's count of episodes; whether any falls short."""
    short = False
    for n in args.num_tiles:
        name = dataset_name(n, args.faces, args.task)
        held = dataset_episodes(datasets / name)
        print(f"[record] {datasets / name}: {held}/{args.episodes} episodes")
        short |= held < args.episodes
    return short


if __name__ == "__main__":
    main()
