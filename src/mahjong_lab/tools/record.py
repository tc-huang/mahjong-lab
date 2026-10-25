"""Record LeRobot datasets of the scripted policy's demonstrations.

Runs in Isaac Lab's environment, e.g. on the GPU pod:

    python -m mahjong_lab.tools.record --num-tiles 1 5 --episodes 1000 \\
        --envs 20 --root dataset/mahjong_v1 \\
        --physics isaacsim_physx --device cuda:0
    python -m mahjong_lab.tools.record --task tray --faces twos \\
        --episodes 1000 --root dataset/mahjong_v1

The reach task records one dataset per number of tiles, reach<NN> or
reach<NN>_<set> with --faces; the tray task one dataset, of the registered
tray task laying out --faces, e.g. tray07_twos. Each holds --episodes
successful episodes. Run with --help for what each option does.

Chunks: a dataset records in chunks of --chunk successful episodes. Chunk i
runs in an env of its own seeded with --seed + i, as an env's episodes
restart their count; every dataset draws from the same seeds. A chunk is an
HDF5 file, <out>/<dataset>/seed<S>.hdf5, laid out as recording.py says, its
failed episodes beside it in seed<S>_failed.hdf5.

A process per chunk: each chunk records in a process of its own, which
starts the simulation anew. Under one Kit session PhysX did not give a
closed env's GPU memory back, and the second chunk of 40 tray envs ran out
of it. --parallel records that many chunks at once, each process planning,
on the CPU, while the others step; on the pod planning took about as long
as stepping.

Conversion: once a chunk is recorded, the repository's uv environment
appends it to the dataset at <root>/<dataset> with
src/data/isaaclab_to_lerobot.py, as LeRobot does not install into Isaac
Lab's environment, while the next chunks record; the file is deleted once
converted. The disk thus holds up to --parallel chunks being recorded, one
recorded and waiting, and one being converted: on the pod's 150 GB, with
Isaac Lab and the uv cache taking 57 GB, two tray processes filled it with
chunks of 50 episodes, 22 GB each; chunks of 25 fit. Without --root, the
files are kept and nothing is converted.

Resuming: rerun the same command. Each dataset's count of episodes tells
which chunks are done; a chunk cut short by a crash is skipped, with its
seed, rather than recorded again, so no episode is recorded twice.

Prints, per chunk, where its wall time went: starting its process, building
the env, planning, stepping (simulating, rendering and exporting), and
waiting for the previous chunk's conversion. Exits with 1 if a dataset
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
from functools import partial
from pathlib import Path

from mahjong_lab.layout import read_grasp, read_layout
from mahjong_lab.runtime import PHYSICS, reach_cfg, session, task_cfg
from mahjong_lab.tasks.common.spec import FACE_SETS, MAX_TILES
from mahjong_lab.tasks.tray.config.so101 import TASKS as TRAY_TASKS
from mahjong_lab.tasks.tray.config.so101 import task_id as tray_task_id
from mahjong_lab.tasks.tray.sampling import target_radius as tray_target_radius
from mahjong_lab.tasks.tray.spec import tray_spec
from mahjong_lab.tasks.tray.variation import (
    STILL,
    TrayVariation,
    add_variation_args,
    variation,
)

ROOT = Path(__file__).resolve().parents[3]
UV = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
MAX_FAILED_FRACTION = 0.1
"""Of a chunk's episodes, the failures that stop the run: the policy
succeeds in every acceptance episode, so more means something broke."""


# Command line.


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    dataset = parser.add_argument_group("datasets")
    dataset.add_argument("--task", choices=("reach", "tray"), default="reach")
    dataset.add_argument(
        "--num-tiles",
        type=int,
        nargs="+",
        default=list(range(1, MAX_TILES + 1)),
        help="reach only: a dataset per number of tiles",
    )
    dataset.add_argument(
        "--faces",
        choices=FACE_SETS,
        default=None,
        help="lay out one tile of each face of this set, into <dataset>_<set>;"
        " for the tray task, the set picks the task, the first registered's"
        " if none",
    )
    dataset.add_argument(
        "--episodes", type=int, required=True, help="successful episodes per dataset"
    )
    dataset.add_argument(
        "--out",
        type=Path,
        default=ROOT / "dataset/mahjong_v1_hdf5",
        help="the chunks' HDF5 files",
    )
    dataset.add_argument(
        "--root",
        type=Path,
        default=None,
        help="the LeRobot datasets; without it nothing is converted",
    )
    dataset.add_argument(
        "--skip-frames",
        type=int,
        default=0,
        help="frames dropped at each episode's start when converting",
    )

    run = parser.add_argument_group("running")
    run.add_argument(
        "--chunk", type=int, default=100, help="successful episodes per chunk"
    )
    run.add_argument("--envs", type=int, default=4, help="envs per chunk")
    run.add_argument("--seed", type=int, default=0, help="the first chunk's seed")
    run.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="chunks recorded at once, each in a process of its own",
    )
    run.add_argument("--physics", choices=PHYSICS, default="newton_mjwarp")
    run.add_argument("--device", default="cpu")

    policy = parser.add_argument_group("the scripted policy")
    policy.add_argument(
        "--start-offset-deg",
        type=float,
        default=0.0,
        help="start each episode's arm off its rest pose by up to this much per joint",
    )
    policy.add_argument(
        "--perturb",
        action="store_true",
        help="push the arm off each hover and back, labeling the steps with the"
        " goals the demonstration intends (scripted.perturbation)",
    )
    policy.add_argument(
        "--detour",
        action="store_true",
        help="tray only: approach the hovers off them at times and come back"
        " through them without a stop, each step labeled with the goal the"
        " servos were sent",
    )
    policy.add_argument(
        "--vary",
        action="store_true",
        help="tray only: draw each pick's grasp, hover and descent speed; never"
        " stop between moves",
    )
    policy.add_argument(
        "--start-still",
        action="store_true",
        help="tray only: hold the arm still for --skip-frames steps before the"
        " first move, so the dataset's first frame shows the arm at its start"
        " with the last episode's tiles gone from RTX's antialiasing",
    )
    policy.add_argument(
        "--target-radius",
        type=float,
        default=None,
        help="tray only: lay targets out to this far from the pan axis [m],"
        " short of where the arm grasps (grasp.json)",
    )
    add_variation_args(parser)

    # Set by Recording on the process it starts to record one chunk.
    parser.add_argument(
        "--worker",
        type=int,
        nargs=3,
        metavar=("INDEX", "SEED", "EPISODES"),
        help=argparse.SUPPRESS,
    )
    return parser


def parse_args() -> argparse.Namespace:
    """The command line, checked; for the tray task, --num-tiles and --faces
    are those of the tray task --faces picks."""
    parser = build_parser()
    args = parser.parse_args()
    if args.task == "tray":
        faces = args.faces or TRAY_TASKS[0][1]
        tray = [n for n, f in TRAY_TASKS if f == faces]
        if not tray:
            parser.error(f"no tray task lays out the {faces} set")
        args.num_tiles, args.faces = tray, faces
    elif args.target_radius is not None:
        parser.error("--target-radius is the tray task's")
    elif args.detour or args.vary or args.start_still or variation(args) != STILL:
        parser.error(
            "--detour, --vary, --start-still and the arm's, front_cam's and"
            " tray's moves are the tray task's"
        )
    if args.start_still and not args.skip_frames:
        parser.error("--start-still holds the arm for --skip-frames steps: give some")
    if args.perturb and args.detour:
        parser.error("--perturb and --detour are either-or")
    if args.perturb and args.vary:
        parser.error("--perturb and --vary are either-or")
    return args


# Datasets and their chunks.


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
    """reach<NN>, or reach<NN>_<set> for a set in FACE_SETS; tray<NN>_<set>
    for the tray task."""
    return f"{task}{num_tiles:02d}" + ("" if faces is None else f"_{faces}")


def dataset_episodes(root: Path) -> int:
    info = root / "meta" / "info.json"
    return json.loads(info.read_text())["total_episodes"] if info.exists() else 0


def chunk_path(out: Path, name: str, chunk: Chunk) -> Path:
    return out / name / f"seed{chunk.seed}.hdf5"


def failed_path(path: Path) -> Path:
    """Where the recorders write the failed episodes of the chunk at path."""
    return path.with_name(f"{path.stem}_failed.hdf5")


def result_path(path: Path) -> Path:
    """Where the process recording into path writes what it recorded."""
    return path.with_name(f"{path.stem}_result.json")


# Recording a chunk, inside Kit.


@dataclass(frozen=True)
class RecordOptions:
    """What the task and the scripted policy do, as the flags of the same
    names say."""

    task: str = "reach"
    faces: str | None = None
    start_offset_deg: float = 0.0
    perturb: bool = False
    target_radius: float | None = None
    detour: bool = False
    vary: bool = False
    start_still_steps: int = 0
    variation: TrayVariation = STILL

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "RecordOptions":
        return cls(
            task=args.task,
            faces=args.faces,
            start_offset_deg=args.start_offset_deg,
            perturb=args.perturb,
            target_radius=args.target_radius,
            detour=args.detour,
            vary=args.vary,
            start_still_steps=args.skip_frames if args.start_still else 0,
            variation=variation(args),
        )


DEFAULTS = RecordOptions()
"""The reach task's scripted policy, as the flags' defaults have it."""


@dataclass
class Recorded:
    succeeded: int = 0
    failed: int = 0
    build_s: float = 0.0
    planning_s: float = 0.0
    stepping_s: float = 0.0


def create_env_cfg(
    num_tiles: int,
    chunk: Chunk,
    path: Path,
    envs: int,
    physics: str,
    device: str,
    options: RecordOptions,
):
    """The task's config, seeded for chunk, its recorders writing to path."""
    from mahjong_lab.recording import recorder_cfg

    if options.task == "tray":
        cfg = task_cfg(
            tray_task_id(num_tiles, options.faces),
            num_envs=envs,
            physics=physics,
            device=device,
            seed=chunk.seed,
            start_offset_deg=options.start_offset_deg,
            vary=options.vary,
            variation=options.variation,
        )
        cfg.target_radius_m = options.target_radius
    else:
        cfg = reach_cfg(
            num_tiles,
            num_envs=envs,
            physics=physics,
            device=device,
            seed=chunk.seed,
            faces=options.faces,
            start_offset_deg=options.start_offset_deg,
        )
    cfg.recorders = recorder_cfg(path)
    return cfg


def tray_file_args(num_tiles: int, cfg, options: RecordOptions) -> dict:
    """What the tray task's files record of how they were recorded, beyond
    recording.file_args."""
    spec = tray_spec(num_tiles, options.faces)
    if options.target_radius is not None:
        spec = replace(spec, target_radius_m=options.target_radius)
    return {
        "target_radius_m": tray_target_radius(spec, read_grasp()),
        "detour": options.detour,
        "vary": options.vary,
        "arm_pose_range": cfg.arm_pose_range,
        "front_cam_jitter": cfg.front_cam_jitter,
        "tray_pose_range": cfg.tray_pose_range,
        "start_still_steps": options.start_still_steps,
    }


def start_rollout(
    env, num_tiles: int, physics: str, options: RecordOptions
) -> tuple[Iterator, Callable[[list[int]], None]]:
    """Describe env's files and make the scripted policy; the steps it takes
    in env, and what adds the plans of the episodes a step began to them."""
    from mahjong_lab.recording import describe_files, record_plans, record_tray_plans
    from mahjong_lab.scripted import bridge, tray_bridge
    from mahjong_lab.scripted.rollout import rollout
    from mahjong_lab.tasks.tray.instruction import instruction as tray_instruction

    layout = read_layout()
    if options.task == "tray":
        describe_files(
            env,
            physics,
            options.perturb,
            tray_instruction,
            tray_file_args(num_tiles, env.cfg, options),
        )
        tray_policy = tray_bridge.make_policy(
            env,
            layout,
            options.perturb,
            options.detour,
            options.vary,
            options.start_still_steps,
        )
        steps = tray_bridge.rollout(env, layout, tray_policy)
        return steps, partial(record_tray_plans, env, tray_policy)
    describe_files(env, physics, options.perturb)
    reach_policy = bridge.make_policy(env, layout, options.perturb)
    return rollout(env, layout, reach_policy), partial(record_plans, env, reach_policy)


def record(
    num_tiles: int,
    chunk: Chunk,
    path: Path,
    envs: int,
    physics: str,
    device: str,
    options: RecordOptions = DEFAULTS,
) -> Recorded:
    """Record chunk's episodes into path, inside a session."""
    # The policy's Newton imports pxr, which must wait for the session's Kit.
    from isaaclab.envs import ManagerBasedRLEnv

    start = time.perf_counter()
    cfg = create_env_cfg(num_tiles, chunk, path, envs, physics, device, options)
    env = ManagerBasedRLEnv(cfg)
    try:
        steps, record_plans = start_rollout(env, num_tiles, physics, options)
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
                    f"{failed_path(path).name}"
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
        failed_path(path).unlink(missing_ok=True)
    return result


def run_worker(args: argparse.Namespace) -> None:
    """Record the one chunk --worker names, as the process a Recording
    started, and leave what it recorded in its result file."""
    (n,) = args.num_tiles
    chunk = Chunk(*args.worker)
    path = chunk_path(args.out.resolve(), dataset_name(n, args.faces, args.task), chunk)
    with session(args.physics, args.device):
        recorded = record(
            n,
            chunk,
            path,
            args.envs,
            args.physics,
            args.device,
            RecordOptions.from_args(args),
        )
        # Written before the session ends: Kit's shutdown ends the process,
        # so nothing after the with block runs, and with exit code 0 even
        # after a failure, so Recording.wait goes by this file instead.
        result_path(path).write_text(json.dumps(asdict(recorded)))


# Background processes.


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
                sys.executable, "-m", "mahjong_lab.tools.record", *argv,
                "--num-tiles", str(n),
                "--worker", str(chunk.index), str(chunk.seed), str(chunk.episodes),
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


# Recording every dataset.


class Pipeline:
    """Up to --parallel chunks recording at once, each converted, one at a
    time, once recorded."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.running: deque[tuple[str, Path | None, Recording]] = deque()
        self.conversion: Conversion | None = None

    def add(self, name: str, root: Path | None, n: int, chunk: Chunk) -> None:
        """Start recording chunk of dataset name, whose LeRobot dataset is at
        root; first finish the oldest chunk if --parallel are running."""
        path = chunk_path(self.args.out.resolve(), name, chunk)
        self.running.append((name, root, Recording(sys.argv[1:], n, chunk, path)))
        if len(self.running) == self.args.parallel:
            self.finish()

    def drain(self) -> None:
        while self.running:
            self.finish()

    def finish(self) -> None:
        """Wait for the oldest chunk, start its conversion once the previous
        one is done, and print where its time went."""
        name, root, recording = self.running.popleft()
        r, wall_s = recording.wait()
        chunk, path = recording.chunk, recording.path
        size = path.stat().st_size / 1e9
        waiting_s = self.conversion.wait() if self.conversion else 0.0
        if root is not None:
            self.conversion = Conversion(
                path,
                root,
                f"local/{root.parent.name}_{name}",
                self.args.episodes,
                self.args.skip_frames,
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

    def kill(self) -> None:
        for _, _, recording in self.running:
            recording.process.kill()

    def wait(self) -> None:
        if self.conversion is not None:
            self.conversion.wait()


def record_datasets(args: argparse.Namespace) -> None:
    """Record each dataset's chunks left, a dataset's all before the next."""
    datasets = args.root.resolve() if args.root else None
    pipeline = Pipeline(args)
    try:
        for n in args.num_tiles:
            name = dataset_name(n, args.faces, args.task)
            root = datasets / name if datasets else None
            done = dataset_episodes(root) if root else 0
            for chunk in chunks(done, args.episodes, args.chunk, args.seed):
                pipeline.add(name, root, n, chunk)
            pipeline.drain()
    finally:
        pipeline.kill()
    pipeline.wait()


def short_of(datasets: Path, args: argparse.Namespace) -> bool:
    """Print each dataset's count of episodes; whether any falls short."""
    short = False
    for n in args.num_tiles:
        name = dataset_name(n, args.faces, args.task)
        held = dataset_episodes(datasets / name)
        print(f"[record] {datasets / name}: {held}/{args.episodes} episodes")
        short |= held < args.episodes
    return short


def main() -> None:
    args = parse_args()
    if args.worker is not None:
        run_worker(args)
        return
    record_datasets(args)
    if args.root is not None and short_of(args.root.resolve(), args):
        sys.exit(1)


if __name__ == "__main__":
    main()
