"""Record a LeRobot dataset of the scripted policy's demonstrations.

Runs in Isaac Lab's environment, e.g. on the GPU pod:

    python -m mahjong_lab.tools.record --num-tiles 5 --episodes 1000 \\
        --envs 20 --root dataset/mahjong_v1 \\
        --physics isaacsim_physx --device cuda:0
    python -m mahjong_lab.tools.record --task tray --faces twos \\
        --episodes 1000 --root dataset/mahjong_v1

A run records one dataset of --episodes successful episodes: for the reach
task, of --num-tiles tiles, reach<NN> or reach<NN>_<set> with --faces; for
the tray task, of the registered tray task laying out --faces, e.g.
tray07_twos. Run with --help for what each option does.

Chunks: the dataset records in chunks of --chunk successful episodes, all
in one env. Chunk i draws its episodes from seed --seed + i, as a new env
seeded with it would, so every dataset draws from the same seeds: the same
layouts, scene moves and plans whichever chunks came before. On Newton the
chunk is the same bit for bit; on PhysX its motions differ slightly from a
new env's, and RTX's images differ from run to run. A chunk is an HDF5 file,
<out>/<dataset>/seed<S>.hdf5, laid out as recording.py says, its failed
episodes beside it in seed<S>_failed.hdf5. A new chunk keeps the env and
changes only its recorders and seed: under one Kit session PhysX did not
give a closed env's GPU memory back, and a second env of 40 tray envs ran
out of it.

Conversion: once a chunk is recorded, the repository's uv environment
appends it to the dataset at <root>/<dataset> with
src/data/isaaclab_to_lerobot.py, as LeRobot does not install into Isaac
Lab's environment, while the next chunk records; the file is deleted once
converted. The disk thus holds one chunk being recorded and one being
converted: a tray chunk of 50 episodes is about 22 GB. Without --root, the
files are kept and nothing is converted.

Resuming: rerun the same command. The dataset's count of episodes tells
which chunks are done; a chunk cut short by a crash is skipped, with its
seed, rather than recorded again, so no episode is recorded twice.

Prints how long building the env took, then, per chunk, where its wall
time went: planning, stepping (simulating, rendering and exporting), and
waiting for the previous chunk's conversion. Fails if the dataset falls
short.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from mahjong_lab.layout import read_grasp, read_layout
from mahjong_lab.runtime import PHYSICS, reach_cfg, session, task_cfg
from mahjong_lab.tasks.common.spec import FACE_SETS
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

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from mahjong_lab.scripted.rollout import Step
    from mahjong_lab.tasks.common.env_cfg import TaskEnvCfg
    from mahjong_lab.tasks.tray.tray_env_cfg import TrayEnvCfg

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

    dataset = parser.add_argument_group("the dataset")
    dataset.add_argument("--task", choices=("reach", "tray"), default="reach")
    dataset.add_argument(
        "--num-tiles",
        type=int,
        default=None,
        help="reach only, and required there: the tiles laid out",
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
        "--episodes", type=int, required=True, help="successful episodes to hold"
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
    run.add_argument("--envs", type=int, default=4, help="envs simulated at once")
    run.add_argument("--seed", type=int, default=0, help="the first chunk's seed")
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
    return parser


def parse_args() -> argparse.Namespace:
    """The command line, checked; for the tray task, --num-tiles and --faces
    are those of the tray task --faces picks."""
    parser = build_parser()
    args = parser.parse_args()
    if args.task == "tray":
        if args.num_tiles is not None:
            parser.error("the tray task's --faces picks its number of tiles")
        faces = args.faces or TRAY_TASKS[0][1]
        tray = [n for n, f in TRAY_TASKS if f == faces]
        if not tray:
            parser.error(f"no tray task lays out the {faces} set")
        (args.num_tiles,), args.faces = tray, faces
    elif args.num_tiles is None:
        parser.error("the reach task needs --num-tiles")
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


# The dataset and its chunks.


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


def dataset_name(num_tiles: int, faces: str | None, task: str) -> str:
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


# Recording, inside a session.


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
    def from_args(cls, args: argparse.Namespace) -> RecordOptions:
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
    planning_s: float = 0.0
    stepping_s: float = 0.0


def create_env_cfg(
    num_tiles: int,
    envs: int,
    physics: str,
    device: str,
    seed: int,
    options: RecordOptions = DEFAULTS,
) -> TaskEnvCfg:
    """The task's config, seeded with seed, recording nothing until
    record_chunk gives it recorders."""
    if options.task == "tray":
        cfg = task_cfg(
            tray_task_id(num_tiles, options.faces),
            num_envs=envs,
            physics=physics,
            device=device,
            seed=seed,
            start_offset_deg=options.start_offset_deg,
            vary=options.vary,
            variation=options.variation,
        )
        cfg.target_radius_m = options.target_radius
        return cfg
    return reach_cfg(
        num_tiles,
        num_envs=envs,
        physics=physics,
        device=device,
        seed=seed,
        faces=options.faces,
        start_offset_deg=options.start_offset_deg,
    )


def tray_file_args(num_tiles: int, cfg: TrayEnvCfg, options: RecordOptions) -> dict:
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
    env: ManagerBasedRLEnv, num_tiles: int, physics: str, options: RecordOptions
) -> tuple[Iterator[Step], Callable[[list[int]], None]]:
    """Describe env's files and make the scripted policy; the steps it takes
    in env, and what adds the plans of the episodes a step began to them."""
    # The policy's Newton imports pxr, which must wait for the session's Kit.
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


@contextmanager
def chunk_recorder(env: ManagerBasedRLEnv, seed: int, path: Path) -> Generator[None]:
    """Have env record into path, drawing its episodes from seed as a new env
    seeded with it would, until the block ends."""
    from isaaclab.managers import RecorderManager

    from mahjong_lab.recording import recorder_cfg
    from mahjong_lab.tasks.common.mdp.events import episode_term

    env.cfg.seed = env.seed(seed)
    episode_term(env).reseed(seed)
    env.recorder_manager = RecorderManager(recorder_cfg(path), env)
    try:
        yield
    finally:
        # Isaac Lab closes the files only once the recorder is collected,
        # which Kit's references put off; the conversion needs them closed.
        env.recorder_manager.close()
        # The episodes still running keep every step's images on the GPU
        # until the recorder is collected, a chunk later: 6 GB for 16 tray
        # envs on PhysX, which filled a 24 GB GPU by the second chunk.
        env.recorder_manager.reset()
        gc.collect()
        torch.cuda.empty_cache()


def record_chunk(
    env: ManagerBasedRLEnv,
    num_tiles: int,
    chunk: Chunk,
    path: Path,
    physics: str,
    options: RecordOptions = DEFAULTS,
) -> Recorded:
    """Record chunk's episodes into path with env, made by create_env_cfg's
    config."""
    with chunk_recorder(env, chunk.seed, path):
        steps, record_plans = start_rollout(env, num_tiles, physics, options)
        recorder = env.recorder_manager
        max_failed = math.ceil(MAX_FAILED_FRACTION * chunk.episodes)
        result = Recorded()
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
    if not result.failed:
        failed_path(path).unlink(missing_ok=True)
    return result


# Conversion, in the background.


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


# Recording the dataset.


class ShortOfEpisodes(RuntimeError):
    """The dataset holds fewer episodes than asked for."""


def record_dataset(args: argparse.Namespace) -> None:
    """Record the chunks the dataset still needs; raises ShortOfEpisodes if
    it ends up short."""
    name = dataset_name(args.num_tiles, args.faces, args.task)
    root = args.root.resolve() / name if args.root else None
    left = chunks(
        dataset_episodes(root) if root else 0, args.episodes, args.chunk, args.seed
    )
    if left:
        record_chunks(args, name, root, left)
    if root is not None:
        held = dataset_episodes(root)
        print(f"[record] {root}: {held}/{args.episodes} episodes")
        if held < args.episodes:
            raise ShortOfEpisodes(f"{root} holds {held} of {args.episodes} episodes")


def record_chunks(
    args: argparse.Namespace, name: str, root: Path | None, left: list[Chunk]
) -> None:
    """Record the chunks left of dataset name, one after another in one env;
    with root, append each to the LeRobot dataset there while the next
    records."""
    from isaaclab.envs import ManagerBasedRLEnv

    options = RecordOptions.from_args(args)
    start = time.perf_counter()
    env = ManagerBasedRLEnv(
        create_env_cfg(
            args.num_tiles, args.envs, args.physics, args.device, left[0].seed, options
        )
    )
    print(f"[record] built the env in {time.perf_counter() - start:.0f} s")
    conversion: Conversion | None = None
    try:
        for chunk in left:
            path = chunk_path(args.out.resolve(), name, chunk)
            r = record_chunk(env, args.num_tiles, chunk, path, args.physics, options)
            size = path.stat().st_size / 1e9
            waiting_s = conversion.wait() if conversion else 0.0
            if root is not None:
                repo_id = f"local/{root.parent.name}_{name}"
                conversion = Conversion(
                    path, root, repo_id, args.episodes, args.skip_frames
                )
            print(
                f"[record] {name} chunk {chunk.index} seed {chunk.seed}: "
                f"{r.succeeded} succeeded, {r.failed} failed, {size:.1f} GB; "
                f"planning {r.planning_s:.0f} s, "
                f"stepping {r.stepping_s:.0f} s, waiting {waiting_s:.0f} s",
                flush=True,
            )
    finally:
        env.close()
    if conversion is not None:
        conversion.wait()


def main() -> None:
    args = parse_args()
    # A failure ends the session with 1: Kit's shutdown ends the process,
    # with 0 for anything else, sys.exit included.
    with session(args.physics, args.device):
        record_dataset(args)


if __name__ == "__main__":
    main()
