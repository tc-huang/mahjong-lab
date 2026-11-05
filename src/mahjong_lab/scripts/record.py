# Copyright 2026 HUANG TZU-CHUN
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Record a LeRobot dataset of the scripted policy's demonstrations.

Runs in Isaac Lab's environment, e.g. on the GPU pod:

    python -m mahjong_lab.scripts.record --faces twos --episodes 1000 \\
        --envs 20 --root dataset --physics isaacsim_physx --device cuda:0
    python -m mahjong_lab.scripts.record --task tray --faces twos --detour \\
        --episodes 1000 --root dataset --physics isaacsim_physx --device cuda:0

A run records one dataset of --episodes successful episodes: for the reach
task, of one tile of each face of --faces' set; for the tray,
stand, stand_rack and rack tasks, of the registered task laying out
--faces. Its name, the same for its directory under --root and its Hub
repo, follows the arguments (dataset_names), e.g.
mahjong_v1_reach07_twos_physx and mahjong_v1_tray07_twos_physx_detour above.
Run with --help for what each option does. The stand and rack tasks take
--detour, --vary and --target-radius, which their policy
applies to the first pick off the pad, or, in a Rack task, to the pick of
the standing tile (scripted.stand_policy, scripted.rack_policy).

Chunks: the dataset records in chunks of --chunk successful episodes, all
in one env. Chunk i draws its episodes from seed --seed + i, as a new env
seeded with it would, so every dataset draws from the same seeds: the same
layouts, scene moves and plans whichever chunks came before. On Newton the
chunk is the same bit for bit; on PhysX its motions differ slightly from a
new env's, and RTX's images differ from run to run. A chunk is an HDF5 file,
<out>/<dataset>/seed<S>.hdf5, laid out as recorder.py says, its failed
episodes beside it in seed<S>_failed.hdf5. A new chunk keeps the env and
changes only its recorders and seed: under one Kit session PhysX did not
give a closed env's GPU memory back, and a second env of 40 tray envs ran
out of it.

Conversion: once a chunk is recorded, the repository's uv environment
appends it to the dataset at <root>/<dataset> with
src/data/isaaclab_to_lerobot.py, as LeRobot does not install into Isaac
Lab's environment, while the next chunk records; the file is deleted once
converted. The disk thus holds one chunk being recorded and one being
converted: a tray chunk of 50 episodes is about 22 GB. A run that fails
still waits for the chunk being converted, which is then in the dataset and
off the disk. Its failed episodes go to <root>/<dataset>_failed alike, how
each ended in its meta/outcomes.jsonl, those of a chunk that failed too
often as well, and each run's count of them to the dataset's
meta/recording.json. Without --root, the files are kept and nothing is
converted.

Workers: --workers N records in N processes at once, each with its own
env and --envs envs, chunk i in worker i % N, while this process, which
simulates nothing, converts the chunks in their order. A worker starts a
chunk only once its last is converted, so the disk holds two chunks a
worker. The dataset is the one a single process records, its chunks drawn
from the same seeds; as above, on PhysX a chunk's motions differ slightly
as whether its env is new differs. Planning runs on the CPU and stalls the
simulation, so on an RTX 5090 three workers of 16 envs recorded 2.6 times
as fast as one of 32 (2026-10-30). A worker that fails stops the others;
one a signal killed, as OVRTX's segfaults do, or whose env failed to
build (BUILD_FAILED), makes record.py exit CRASHED (record_args), for the
caller to rerun it and resume.

Resuming: rerun the same command. The dataset's count of episodes tells
which chunks are left; a chunk cut short by a crash is skipped, with its
seed, rather than recorded again, so no episode is recorded twice. Its
meta/recording.json (recording_meta) keeps what it was recorded with: a
run that would add episodes recorded otherwise, with other arguments than
--episodes, --out, --root and --device or other code than the episodes
depend on, or from seeds its episodes already drew from, fails before it
records, and each run that adds episodes is logged there.

--renderer mirabilis renders the cameras with mirabilis instead of the
engine's renderer, in --mirabilis-quality's tier, as serve.py's does: on a
Mac, from mirabilis' environment, on an engine without Kit (KITLESS). The
files' env_args record the renderer.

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
import sys
import time
import traceback
from collections.abc import Generator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import torch

from mahjong_lab import recording_meta
from mahjong_lab.dataset_names import FAILED, dataset_name
from mahjong_lab.layout import read_grasp, read_layout
from mahjong_lab.runtime import (
    RENDERER,
    reach_cfg,
    session,
    task_cfg,
)
from mahjong_lab.scripts.record_args import (
    BUILD_FAILED,
    CONVERSION_CRASHED,
    CRASHED,
    RACK_KINDS,
    REGISTERED,
    crashed,
    parse_args,
)
from mahjong_lab.scripts.variation_args import variation
from mahjong_lab.tasks.rack.config.so101 import task_id as rack_task_id
from mahjong_lab.tasks.stand.config.so101 import task_id as stand_task_id
from mahjong_lab.tasks.tray.config.so101 import task_id as tray_task_id
from mahjong_lab.tasks.tray.sampling import target_radius as tray_target_radius
from mahjong_lab.tasks.tray.spec import tray_spec
from mahjong_lab.tasks.tray.variation import STILL, TrayVariation

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from mahjong_lab.scripted.expert import Expert
    from mahjong_lab.tasks.common.env_cfg import TaskEnvCfg
    from mahjong_lab.tasks.tray.tray_env_cfg import TrayEnvCfg

REPO = Path(__file__).resolve().parents[3]
"""The repository root, the uv project the conversion runs in."""
UV = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
UV_PYTHON = [UV, "run", "--project", str(REPO), "--frozen", "--no-dev", "python"]
"""Python in the repository's uv environment, where LeRobot and pandas are."""
MAX_FAILED_FRACTION = 0.1
"""Of a chunk's episodes, the failures that stop the run: the policy
succeeds in every acceptance episode, so more means something broke."""


# The dataset and its chunks.


@dataclass(frozen=True)
class Chunk:
    """One HDF5 file's share of the dataset."""

    index: int
    """Its place among the dataset's chunks, from 0."""
    seed: int
    """What its episodes draw from: --seed plus index."""
    successes: int
    """The successful episodes it records at least: a step that ends it may
    end another episode or two successfully as well."""


def chunks_left(
    held: int, total: int, chunk_size: int, first_seed: int, first_free: int = 0
) -> list[Chunk]:
    """The chunks a dataset of total episodes still needs once it holds held
    of them: chunks of chunk_size successful episodes, the last of what is
    left, chunk i drawing from first_seed + i, from chunk first_free on."""
    todo = []
    # The first chunk with none of its episodes in the dataset, as far as
    # held tells. A chunk cut short by a crash has some: recording it again
    # would draw the same episodes from its seed, so it is skipped and one
    # more chunk at the end makes up its share. A chunk that added a success
    # or two over chunk_size can make this skip a chunk never recorded, which
    # costs a seed but repeats nothing. Runs that each ended on a short
    # chunk, as the record job's stretches of 250 in chunks of 16
    # do, used more chunks than held tells: first_free, the chunk after the
    # last seed the dataset drew from, comes first then.
    index = max(math.ceil(held / chunk_size), first_free)
    still_needed = total - held
    while still_needed > 0:
        todo.append(Chunk(index, first_seed + index, min(chunk_size, still_needed)))
        still_needed -= chunk_size
        index += 1
    return todo


def episodes_held(dataset_dir: Path) -> int:
    """How many episodes the LeRobot dataset at dataset_dir holds; 0 before
    it exists."""
    info = dataset_dir / "meta" / "info.json"
    return json.loads(info.read_text())["total_episodes"] if info.exists() else 0


def chunk_path(out: Path, name: str, chunk: Chunk) -> Path:
    """The HDF5 file chunk of the dataset name records into, under out, the
    directory of every dataset's files (--out)."""
    return out / name / f"seed{chunk.seed}.hdf5"


class TooManyFailures(RuntimeError):
    """More of a chunk's episodes failed than MAX_FAILED_FRACTION allows."""


def failed_path(path: Path) -> Path:
    """Where the recorders write the failed episodes of the chunk at path."""
    return path.with_name(f"{path.stem}_failed.hdf5")


# Recording, inside a session.


@dataclass(frozen=True)
class RecordOptions:
    """What the task, the scripted policy and the cameras do, as the flags
    of the same names say; start_still_steps is --skip-frames, and
    mirabilis --mirabilis-quality with
    --renderer mirabilis, else None."""

    task: str = "reach"
    faces: str | None = None
    start_offset_deg: float = 0.0
    perturb: bool = False
    target_radius: float | None = None
    detour: bool = False
    vary: bool = False
    start_still_steps: int = 0
    variation: TrayVariation = STILL
    mirabilis: str | None = None
    material_albedo_scales: dict[str, float] | None = None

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
            start_still_steps=args.skip_frames,
            variation=variation(args),
            material_albedo_scales=args.mirabilis_material_albedo_scales,
            mirabilis=(
                args.mirabilis_quality if args.renderer == "mirabilis" else None
            ),
        )


DEFAULT_OPTIONS = RecordOptions()
"""The reach task's scripted policy, as the flags' defaults have it."""


@dataclass
class ChunkResult:
    """What recording a chunk came to."""

    succeeded: int = 0
    """Episodes exported to the chunk's file."""
    failed: int = 0
    """Episodes exported to its failed file."""
    planning_s: float = 0.0
    """Time the scripted policy spent planning episodes as they began [s],
    the GPU idle meanwhile; the tray's places, planned as each step's
    action is, count as stepping."""
    stepping_s: float = 0.0
    """Time the env spent stepping: simulating, rendering and exporting [s]."""


def create_env_cfg(
    num_tiles: int,
    envs: int,
    physics: str,
    device: str,
    seed: int,
    options: RecordOptions = DEFAULT_OPTIONS,
) -> TaskEnvCfg:
    """The config of the task options names, with num_tiles tiles and envs
    environments simulated at once, on physics, one of PHYSICS, and device,
    seeded with seed. It records nothing until record_chunk gives it
    recorders."""
    if options.task in REGISTERED:
        # The policy's Newton imports pxr, which must wait for the session's Kit.
        from mahjong_lab.scripted.grasp import VARY_SPREAD_M

        cfg = task_cfg(
            registered_task_id(options.task, num_tiles, options.faces),
            num_envs=envs,
            physics=physics,
            device=device,
            seed=seed,
            start_offset_deg=options.start_offset_deg,
            grasp_spread_m=VARY_SPREAD_M if options.vary else 0.0,
            variation=options.variation,
            mirabilis=options.mirabilis,
        )
        cfg.target_radius_m = options.target_radius
    else:
        cfg = reach_cfg(
            num_tiles,
            num_envs=envs,
            physics=physics,
            device=device,
            seed=seed,
            faces=options.faces,
            start_offset_deg=options.start_offset_deg,
            mirabilis=options.mirabilis,
        )
    if options.material_albedo_scales is not None:
        if options.mirabilis not in ("high", "mac"):
            raise ValueError(
                "material albedo calibration requires mirabilis high or mac"
            )
        for camera in ("front_cam", "gripper_cam"):
            getattr(cfg.scene, camera).renderer_cfg.material_albedo_scales = dict(
                options.material_albedo_scales
            )
    return cfg


def renderer_name(physics: str, options: RecordOptions) -> str:
    """The cameras' renderer as the files record it: the engine's preset,
    runtime.RENDERER's, or mirabilis_<quality>."""
    if options.mirabilis:
        return f"mirabilis_{options.mirabilis}"
    return RENDERER[physics]


def registered_task_id(task: str, num_tiles: int, faces: str | None) -> str:
    """The gymnasium ID of --task task's registered task with num_tiles
    tiles of faces."""
    if task == "tray":
        return tray_task_id(num_tiles, faces)
    if task == "stand":
        return stand_task_id(num_tiles, faces)
    return rack_task_id(RACK_KINDS[task], num_tiles, faces)


def tray_file_args(num_tiles: int, cfg: TrayEnvCfg, options: RecordOptions) -> dict:
    """What the tray task's files record of how they were recorded, beyond
    recording.file_args: cfg's ranges the arm, front_cam and tray move
    within, and how options laid the targets out and moved the arm."""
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


def stand_file_args(num_tiles: int, options: RecordOptions) -> dict:
    """What the stand and rack tasks' files record of how they were
    recorded, beyond recording.file_args: how options laid the targets out
    and moved the arm, and for a rack task where its episodes start."""
    from mahjong_lab.tasks.rack.spec import rack_spec
    from mahjong_lab.tasks.stand.sampling import target_radius
    from mahjong_lab.tasks.stand.spec import stand_spec

    standing = options.task == "rack"
    spec = (
        stand_spec(num_tiles, options.faces)
        if options.task == "stand"
        else rack_spec(num_tiles, options.faces, standing)
    )
    if options.target_radius is not None:
        spec = replace(spec, target_radius_m=options.target_radius)
    args = {
        "target_radius_m": target_radius(spec, read_grasp()),
        "detour": options.detour,
        "vary": options.vary,
        "start_still_steps": options.start_still_steps,
    }
    if options.task in RACK_KINDS:
        args["start_standing"] = standing
    return args


def describe_chunk_files(
    env: ManagerBasedRLEnv, num_tiles: int, physics: str, options: RecordOptions
) -> None:
    """Have env's files say how they were recorded: num_tiles, physics, the
    cameras' renderer, the task's kind and faces and options among it, and the seed env's episodes
    draw from."""
    from mahjong_lab.recorder import describe_files
    from mahjong_lab.tasks.rack.instruction import instruction as rack_instruction
    from mahjong_lab.tasks.reach.instruction import instruction as reach_instruction
    from mahjong_lab.tasks.stand.instruction import instruction as stand_instruction
    from mahjong_lab.tasks.tray.instruction import instruction as tray_instruction

    renderer = {
        "renderer": renderer_name(physics, options),
        "kind": options.task,
        "faces": options.faces,
    }
    if options.task == "tray":
        describe_files(
            env,
            physics,
            options.perturb,
            tray_instruction,
            renderer | tray_file_args(num_tiles, env.cfg, options),
        )
    elif options.task in REGISTERED:
        describe_files(
            env,
            physics,
            options.perturb,
            stand_instruction if options.task == "stand" else rack_instruction,
            renderer | stand_file_args(num_tiles, options),
        )
    else:
        describe_files(env, physics, options.perturb, reach_instruction, renderer)


def scripted_expert(env: ManagerBasedRLEnv, options: RecordOptions) -> Expert[Any]:
    """The scripted policy options asks for, bound to env."""
    # The policy's Newton imports pxr, which must wait for the session's Kit.
    from mahjong_lab.scripted.rack_bridge import rack_expert
    from mahjong_lab.scripted.reach_bridge import ReachExpert
    from mahjong_lab.scripted.stand_bridge import StandExpert
    from mahjong_lab.scripted.tray_bridge import TrayExpert

    layout = read_layout()
    if options.task == "tray":
        return TrayExpert(
            env,
            layout,
            options.perturb,
            options.detour,
            options.vary,
            options.start_still_steps,
        )
    if options.task == "stand":
        return StandExpert(
            env, layout, options.detour, options.vary, options.start_still_steps
        )
    if options.task in RACK_KINDS:
        return rack_expert(
            env, layout, options.detour, options.vary, options.start_still_steps
        )
    return ReachExpert(env, layout, options.perturb, options.start_still_steps)


@contextmanager
def recording_chunk(
    env: ManagerBasedRLEnv,
    seed: int,
    path: Path,
    num_tiles: int,
    physics: str,
    options: RecordOptions = DEFAULT_OPTIONS,
) -> Generator[None]:
    """Have env record into path, drawing its episodes from seed as a new env
    seeded with it would, until the block ends; the file says how, as
    describe_chunk_files has it."""
    from isaaclab.managers import RecorderManager

    from mahjong_lab.recorder import recorder_cfg
    from mahjong_lab.tasks.common.mdp.events import episode_term

    env.cfg.seed = env.seed(seed)
    episode_term(env).reseed(seed)
    # After the reseed, whose seed the description names, and before the
    # first episode is exported, which writes the description.
    describe_chunk_files(env, num_tiles, physics, options)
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


def record_step[P](
    env: ManagerBasedRLEnv, expert: Expert[P], new_plans: dict[int, P]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Step env once with expert, as its recorder records it: the goals the
    demonstration intends, which label the step, beside the ones the
    servos are sent, and the plans new_plans, which expert.reset has just
    returned for the episodes that begin at this step. Returns env.step's
    terminated and truncated."""
    recorder = env.recorder_manager
    intended_action = expert.select_action()
    taken_action = expert.pushed(intended_action)
    recorder.add_to_episodes("intended_actions", intended_action)
    _, _, terminated, truncated, _ = env.step(taken_action)
    if new_plans:
        recorder.add_to_episodes("plan", expert.plan_fields(new_plans), list(new_plans))
    return terminated, truncated


def record_chunk(
    env: ManagerBasedRLEnv,
    num_tiles: int,
    chunk: Chunk,
    path: Path,
    physics: str,
    options: RecordOptions = DEFAULT_OPTIONS,
) -> ChunkResult:
    """Record chunk's episodes into path with env, made from
    create_env_cfg's config for num_tiles and options; physics, the preset
    env runs on, goes into the files' description."""
    from mahjong_lab.scripted.bridge import episodes_ended

    with recording_chunk(env, chunk.seed, path, num_tiles, physics, options):
        expert = scripted_expert(env, options)
        recorder = env.recorder_manager
        max_failed = math.ceil(MAX_FAILED_FRACTION * chunk.successes)
        result = ChunkResult()
        start = time.perf_counter()
        env.reset()
        # Every environment begins an episode at the reset; after that, those
        # a step ends begin their next, the env having reset them.
        started_env_ids = list(range(env.num_envs))
        while result.succeeded < chunk.successes:
            plan_start = time.perf_counter()
            new_plans = expert.reset(started_env_ids)
            result.planning_s += time.perf_counter() - plan_start
            terminated, truncated = record_step(env, expert, new_plans)
            result.succeeded = recorder.exported_successful_episode_count
            result.failed = recorder.exported_failed_episode_count
            if result.failed > max_failed:
                raise TooManyFailures(
                    f"{result.failed} episodes failed in {path}; see "
                    f"{failed_path(path).name}"
                )
            started_env_ids = episodes_ended(terminated, truncated)
        # The episodes the other environments are midway through are
        # dropped with the recorder.
        result.stepping_s = time.perf_counter() - start - result.planning_s
    if not result.failed:
        failed_path(path).unlink(missing_ok=True)
    return result


# Conversion, in the background.


def conversion_command(
    path: Path,
    dataset_dir: Path,
    repo_id: str,
    max_episodes: int,
    skip_frames: int,
    include_failed: bool = False,
    vcodec: str | None = None,
) -> list[str]:
    """What appends the successful episodes of the HDF5 file at path to the
    LeRobot dataset at dataset_dir, as repo_id, in the repository's uv
    environment. max_episodes caps the dataset's episodes, not the file's,
    0 for no cap; skip_frames frames are dropped at each episode's start;
    include_failed converts the failed episodes too; vcodec encodes a new
    dataset's videos, LeRobot's default if None. The frames stream to the
    encoders: a 16-episode tray chunk converted in 35 s against 71 s through
    PNG files, its videos decoding to the same frames (2026-10-30)."""
    # fmt: off
    return [
        UV, "run", "--frozen", "--no-dev", "python",
        "-m", "data.isaaclab_to_lerobot", str(path),
        "--repo-id", repo_id, "--root", str(dataset_dir),
        "--max-episodes", str(max_episodes),
        "--skip-frames", str(skip_frames),
        "--streaming",
        *(["--include-failed"] if include_failed else []),
        *(["--vcodec", vcodec] if vcodec else []),
    ]
    # fmt: on


def convert(command: list[str], path: Path) -> None:
    """Run command, the conversion of the file at path, in REPO, then delete
    the file: as soon as it succeeds, rather than when someone waits for it,
    to free the disk sooner."""
    subprocess.run(
        command,
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        check=True,
    )
    path.unlink()


def convert_all(conversions: list[tuple[list[str], Path]]) -> None:
    for command, path in conversions:
        convert(command, path)


class Converter:
    """Runs conversions, conversion_command's or another, in the
    background, one at a time: the disk holds the file being converted and
    the one being written, no more. Leaving its block waits for the
    conversion still running, on an error too: Kit's shutdown ends the
    process, which would leave the conversion running on its own, writing
    the dataset, and its file on the disk once converted."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._running: Future[None] | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, error_type, error, traceback) -> None:
        try:
            if error_type is None:
                self.wait()
        finally:
            # Waits for the conversion; with an error already on its way, the
            # conversion's own goes no further than its output.
            self._executor.shutdown()

    def submit(self, command: list[str], path: Path) -> float:
        """Wait for the conversion running, then convert the file at path
        with command and delete it; returns how long it waited [s]."""
        return self.submit_all([(command, path)])

    def submit_all(self, conversions: list[tuple[list[str], Path]]) -> float:
        """As submit, for each (command, path) of conversions in turn."""
        waited_s = self.wait()
        self._running = self._executor.submit(convert_all, conversions)
        return waited_s

    def wait(self) -> float:
        """Wait for the conversion running, if any, raising what it raised;
        returns how long it waited [s]."""
        start = time.perf_counter()
        running, self._running = self._running, None
        if running is not None:
            running.result()
        return time.perf_counter() - start


# Recording in workers.

WORKER_POLL_S = 2.0
"""How often a worker and record.py look at the files to see a chunk done
or converted [s]."""


class WorkerFailed(RuntimeError):
    """A worker exited before recording a chunk of its share, or failed."""

    def __init__(self, message: str, returncode: int):
        super().__init__(message)
        self.returncode = returncode


def done_path(path: Path) -> Path:
    """The file a worker writes once the chunk at path is recorded: its
    ChunkResult and how long the worker's env took to build."""
    return path.with_suffix(".done.json")


def worker_shares(todo: list[Chunk], workers: int) -> list[list[Chunk]]:
    """todo dealt in turn to up to workers workers: chunk i to i % workers."""
    return [share for k in range(workers) if (share := todo[k::workers])]


def share_arg(share: list[Chunk]) -> str:
    """share as --worker-chunks takes it: index:successes, comma-separated."""
    return ",".join(f"{chunk.index}:{chunk.successes}" for chunk in share)


def parse_share(text: str, first_seed: int) -> list[Chunk]:
    """--worker-chunks' chunks, chunk i drawing from first_seed + i."""
    chunks = []
    for item in text.split(","):
        index, successes = (int(v) for v in item.split(":"))
        chunks.append(Chunk(index, first_seed + index, successes))
    return chunks


def worker_argv(argv: list[str]) -> list[str]:
    """record.py's argv for a worker: argv without --workers and --root, so
    that it records and converts nothing itself."""
    out: list[str] = []
    skip = False
    for arg in argv:
        if skip:
            skip = False
        elif arg in ("--workers", "--root"):
            skip = True
        elif not arg.startswith(("--workers=", "--root=")):
            out.append(arg)
    return out


def wait_converted(path: Path) -> None:
    """Wait for the chunk at path to be converted, its file deleted, so a
    worker keeps no more than it and the chunk it records on the disk; exit
    if record.py, the parent, is gone."""
    parent = os.getppid()
    while path.exists():
        if os.getppid() != parent:
            sys.exit(f"record.py is gone; {path} not converted")
        time.sleep(WORKER_POLL_S)


def wait_recorded(
    path: Path, worker: subprocess.Popen, others: tuple[subprocess.Popen, ...] = ()
) -> dict:
    """The done file of the chunk at path once worker writes it, removed;
    raises WorkerFailed if worker exits first, or any of others crashed
    (crashed): one whose env failed to build on 2026-10-30 was found two
    chunks late. Another that failed otherwise is found at its own chunk,
    whose failed episodes are then converted."""
    done = done_path(path)
    while not done.exists():
        if worker.poll() is not None and not done.exists():
            raise WorkerFailed(
                f"worker {worker.pid} exited {worker.returncode} before {path.name}",
                worker.returncode,
            )
        for other in others:
            if other.poll() is not None and crashed(other.returncode):
                raise WorkerFailed(
                    f"worker {other.pid} exited {other.returncode}"
                    f" while {path.name} was recorded",
                    other.returncode,
                )
        time.sleep(WORKER_POLL_S)
    result = json.loads(done.read_text())
    done.unlink()
    return result


def record_in_workers(
    args: argparse.Namespace,
    argv: list[str],
    name: str,
    dataset_dir: Path | None,
    todo: list[Chunk],
    timing: dict | None = None,
) -> None:
    """Record todo as record_chunks does, in args.workers processes at once,
    each with its own env and share of the chunks (worker_shares), as
    record.py run with argv and --worker-chunks. Each chunk is converted
    here in the chunks' order, so the dataset is the one record_chunks
    makes. A worker starts a chunk only once its last one is converted. A
    worker that fails stops the others; the chunks before the one it
    failed are converted, its failed episodes too."""
    shares = worker_shares(todo, args.workers)
    base = [sys.executable, "-m", "mahjong_lab.scripts.record", *worker_argv(argv)]
    workers = [
        subprocess.Popen([*base, "--worker-chunks", share_arg(share)], cwd=REPO)
        for share in shares
    ]
    owner = {
        c.index: w for w, share in zip(workers, shares, strict=True) for c in share
    }
    if timing is not None:
        timing.update(build_s=None, chunks=[])
    try:
        with Converter() as converter:
            for chunk in todo:
                path = chunk_path(args.out.resolve(), name, chunk)
                try:
                    done = wait_recorded(path, owner[chunk.index], tuple(workers))
                except WorkerFailed as failed:
                    # A crashed worker's files are cut short; a rerun
                    # removes them (remove_stale).
                    if dataset_dir is not None and not crashed(failed.returncode):
                        converter.submit_all(failed_conversion(args, dataset_dir, path))
                    raise
                build_s = done.pop("build_s")
                recorded = ChunkResult(**done)
                size_gb = path.stat().st_size / 1e9
                waiting_s = 0.0
                if dataset_dir is not None:
                    waiting_s = convert_chunk(converter, args, dataset_dir, name, path)
                if timing is not None:
                    timing["build_s"] = round(max(timing["build_s"] or 0, build_s), 1)
                    timing["chunks"].append(chunk_timing(chunk, recorded, waiting_s))
                report(name, chunk, recorded, size_gb, waiting_s)
        for worker in workers:
            if worker.wait():
                raise WorkerFailed(
                    f"worker {worker.pid} exited {worker.returncode}",
                    worker.returncode,
                )
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()


# Recording the dataset.


def gpu_info(device: str) -> dict | None:
    """The GPU device records on, if it is one: its name, memory, driver
    and the CUDA PyTorch was built with."""
    if not (device.startswith("cuda") and torch.cuda.is_available()):
        return None
    props = torch.cuda.get_device_properties(torch.device(device))
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        ).stdout.split("\n")[0].strip() or None  # fmt: skip
    except FileNotFoundError:
        driver = None
    return {
        "name": props.name,
        "memory_gb": round(props.total_memory / 2**30, 1),
        "driver": driver,
        "cuda": torch.version.cuda,
    }


def failed_dataset(dataset_dir: Path) -> Path:
    """Where the dataset at dataset_dir's failed episodes go."""
    return dataset_dir.with_name(dataset_dir.name + FAILED)


def remove_stale(path: Path) -> None:
    """Delete what a crash left of the chunk at path before it is recorded:
    a converted chunk's files are gone, so any still there are a crashed
    run's, cut short, and h5py fails opening such a file again."""
    for stale in (path, failed_path(path), done_path(path)):
        if stale.exists():
            print(f"[record] removing {stale.name}, left by a crash", flush=True)
            stale.unlink()


def failed_conversion(
    args: argparse.Namespace, dataset_dir: Path, path: Path
) -> list[tuple[list[str], Path]]:
    """The conversion of the chunk at path's failed episodes, if any, into
    failed_dataset, how each ended in its meta/outcomes.jsonl."""
    failed = failed_path(path)
    if not failed.exists():
        return []
    root = failed_dataset(dataset_dir)
    command = conversion_command(
        failed,
        root,
        f"local/{root.name}",
        0,
        args.skip_frames,
        include_failed=True,
        vcodec=args.vcodec,
    )
    return [(command, failed)]


class ShortOfEpisodes(RuntimeError):
    """The dataset holds fewer episodes than asked for."""


def record_dataset(args: argparse.Namespace, argv: list[str]) -> None:
    """Record the chunks the dataset args names still needs; raises
    ShortOfEpisodes if it ends up short of --episodes, and
    recording_meta.Mismatch if it holds episodes recorded otherwise or
    from the seeds to come. What a run adds is logged in its
    meta/recording.json, failed or not, with argv, the command line args
    came from, and its episodes that failed go to failed_dataset, logged
    alike."""
    name = dataset_name(args)
    if args.worker_chunks:
        record_chunks(args, name, None, parse_share(args.worker_chunks, args.seed))
        return
    dataset_dir = args.root.resolve() / name if args.root else None
    held = episodes_held(dataset_dir) if dataset_dir else 0
    drawn = (
        recording_meta.held_seeds(dataset_dir, UV_PYTHON)
        if held and dataset_dir is not None
        else None
    )
    first_free = max(drawn) - args.seed + 1 if drawn else 0
    todo = chunks_left(held, args.episodes, args.chunk, args.seed, first_free)
    record = (
        partial(record_in_workers, args, argv)
        if args.workers > 1
        else partial(record_chunks, args)
    )
    if todo and dataset_dir is not None:
        identity = recording_meta.identity(args, REPO)
        seeds_before: set[int] | None = set()
        if held:
            recording_meta.check_resume(
                dataset_dir, identity, args.seed, todo[0].seed, UV_PYTHON
            )
            seeds_before = recording_meta.held_seeds(dataset_dir, UV_PYTHON)
        started = recording_meta.now()
        failed_dir = failed_dataset(dataset_dir)
        failed_held = episodes_held(failed_dir)
        failed_seeds_before = (
            recording_meta.held_seeds(failed_dir, UV_PYTHON) if failed_held else set()
        )
        timing: dict = {}
        try:
            record(name, dataset_dir, todo, timing)
        finally:
            if (failed_after := episodes_held(failed_dir)) > failed_held:
                failed_seeds = recording_meta.held_seeds(failed_dir, UV_PYTHON)
                recording_meta.log_stretch(
                    failed_dir,
                    identity,
                    REPO,
                    started,
                    (failed_held, failed_after),
                    None
                    if failed_seeds is None or failed_seeds_before is None
                    else sorted(failed_seeds - failed_seeds_before),
                    argv,
                    gpu_info(args.device),
                )
            if (after := episodes_held(dataset_dir)) > held:
                seeds_after = recording_meta.held_seeds(dataset_dir, UV_PYTHON)
                recording_meta.log_stretch(
                    dataset_dir,
                    identity,
                    REPO,
                    started,
                    (held, after),
                    None
                    if seeds_after is None or seeds_before is None
                    else sorted(seeds_after - seeds_before),
                    argv,
                    gpu_info(args.device),
                    sum(c["failed"] for c in timing.get("chunks", [])),
                    timing,
                )
    elif todo:
        record(name, dataset_dir, todo)
    if dataset_dir is not None:
        held = episodes_held(dataset_dir)
        print(f"[record] {dataset_dir}: {held}/{args.episodes} episodes")
        if held < args.episodes:
            raise ShortOfEpisodes(
                f"{dataset_dir} holds {held} of {args.episodes} episodes"
            )


def convert_chunk(
    converter: Converter,
    args: argparse.Namespace,
    dataset_dir: Path,
    name: str,
    path: Path,
) -> float:
    """Convert the chunk at path, its failed episodes too, into the dataset
    at dataset_dir and failed_dataset, once the conversion running ends;
    returns how long that took [s]."""
    command = conversion_command(
        path,
        dataset_dir,
        f"local/{name}",
        args.episodes,
        args.skip_frames,
        vcodec=args.vcodec,
    )
    return converter.submit_all(
        [(command, path), *failed_conversion(args, dataset_dir, path)]
    )


def chunk_timing(chunk: Chunk, recorded: ChunkResult, waiting_s: float) -> dict:
    """The chunk's entry in a stretch's timing (recording_meta.log_stretch)."""
    return {
        "seed": chunk.seed,
        "succeeded": recorded.succeeded,
        "failed": recorded.failed,
        "planning_s": round(recorded.planning_s, 1),
        "stepping_s": round(recorded.stepping_s, 1),
        "waiting_s": round(waiting_s, 1),
    }


def report(
    name: str, chunk: Chunk, recorded: ChunkResult, size_gb: float, waiting_s: float
) -> None:
    print(
        f"[record] {name} chunk {chunk.index} seed {chunk.seed}: "
        f"{recorded.succeeded} succeeded, {recorded.failed} failed, "
        f"{size_gb:.1f} GB; planning {recorded.planning_s:.0f} s, "
        f"stepping {recorded.stepping_s:.0f} s, waiting {waiting_s:.0f} s",
        flush=True,
    )


def record_chunks(
    args: argparse.Namespace,
    name: str,
    dataset_dir: Path | None,
    todo: list[Chunk],
    timing: dict | None = None,
) -> None:
    """Record todo, chunks of the dataset name, one after another in one env
    as args sets it up; with dataset_dir, convert each into the LeRobot
    dataset there while the next records, and its failed episodes into
    <dataset_dir>_failed (failed_dataset), those of a chunk that failed too
    often too. timing gets build_s, how long building the env took, and
    chunks, each recorded chunk's seed, episodes succeeded and failed, and
    seconds planning, stepping and waiting for the previous conversion."""
    from isaaclab.envs import ManagerBasedRLEnv

    options = RecordOptions.from_args(args)
    start = time.perf_counter()
    # Every chunk reseeds the env; the first chunk's seed only starts it.
    try:
        env = ManagerBasedRLEnv(
            create_env_cfg(
                args.num_tiles,
                args.envs,
                args.physics,
                args.device,
                todo[0].seed,
                options,
            )
        )
    except Exception:  # noqa: BLE001
        # Nothing is recorded yet, so a rerun resumes; os._exit, as Kit ends
        # the session with 0 or 1 whatever sys.exit says (fail_inside).
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(BUILD_FAILED)
    build_s = time.perf_counter() - start
    print(f"[record] built the env in {build_s:.0f} s")
    if timing is not None:
        timing.update(build_s=round(build_s, 1), chunks=[])
    with Converter() as converter:
        try:
            previous = None
            for chunk in todo:
                path = chunk_path(args.out.resolve(), name, chunk)
                if args.worker_chunks and previous is not None:
                    wait_converted(previous)
                if args.root is not None or args.worker_chunks:
                    remove_stale(path)
                try:
                    recorded = record_chunk(
                        env, args.num_tiles, chunk, path, args.physics, options
                    )
                except TooManyFailures:
                    # They are what tells what broke; the host may go with
                    # the files.
                    if dataset_dir is not None:
                        converter.submit_all(failed_conversion(args, dataset_dir, path))
                    raise
                size_gb = path.stat().st_size / 1e9
                waiting_s = 0.0
                if dataset_dir is not None:
                    waiting_s = convert_chunk(converter, args, dataset_dir, name, path)
                if args.worker_chunks:
                    done_path(path).write_text(
                        json.dumps({"build_s": build_s, **asdict(recorded)})
                    )
                if timing is not None:
                    timing["chunks"].append(chunk_timing(chunk, recorded, waiting_s))
                if not args.worker_chunks:
                    report(name, chunk, recorded, size_gb, waiting_s)
                previous = path
        finally:
            env.close()


def main() -> None:
    args = parse_args(description=__doc__)
    if args.workers > 1 and not args.worker_chunks:
        # The workers simulate; this process only converts.
        try:
            record_dataset(args, sys.argv[1:])
        except WorkerFailed as failed:
            if not crashed(failed.returncode):
                raise
            print(f"[record] {failed}: rerun to resume", flush=True)
            sys.exit(CRASHED)
        except subprocess.CalledProcessError as failed:
            if not crashed(failed.returncode):
                raise
            print(
                f"[record] a conversion exited {failed.returncode}: the dataset may"
                " be cut short; rerun from its last pushed copy",
                flush=True,
            )
            sys.exit(CONVERSION_CRASHED)
        return
    # A failure ends the session with 1: Kit's shutdown ends the process,
    # with 0 for anything else, sys.exit included.
    mirabilis = args.mirabilis_quality if args.renderer == "mirabilis" else None
    with session(args.physics, args.device, mirabilis=mirabilis):
        record_dataset(args, sys.argv[1:])


if __name__ == "__main__":
    main()
