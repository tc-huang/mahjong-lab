"""Record the reach tasks' LeRobot datasets with the scripted policy: one
dataset per number of tiles, of --episodes successful episodes.

Runs in Isaac Lab's environment, e.g. on the GPU pod:

    python -m env.mahjong.tools.record --num-tiles 1 5 --episodes 1000 \
        --envs 20 --root dataset/mahjong_v1 \
        --physics isaacsim_physx --device cuda:0

Each number of tiles N records in chunks of --chunk successful episodes, each
chunk from an env of its own seeded with --seed plus the chunk's index, as an
env's episodes restart their count; every N draws from the same seeds. A
chunk is an HDF5 file, <out>/reach<NN>/seed<S>.hdf5, laid out as recording.py
says, its failed episodes beside it in seed<S>_failed.hdf5. Once a chunk is
recorded, the repository's uv environment appends it to the dataset at
<root>/reach<NN> with src/data/isaaclab_to_lerobot.py, as LeRobot does not
install into Isaac Lab's, while the next chunk records; the converted file
is then deleted. Without --root, the files are kept and nothing converted.

Rerun the same command to resume: each dataset's count of episodes tells
which chunks are done. A chunk cut short by a crash is not recorded again
but skipped, with its seed, so no episode is recorded twice.

--start-offset-deg starts each episode's arm off its rest pose by up to
that much per joint; --perturb pushes the arm off each hover and back,
labeling the steps with the goals the demonstration intends
(scripted.perturbation). The files' env_args record both.

Prints, per chunk, where its wall time went: building the env, planning,
stepping (simulating, rendering and exporting), and waiting for the
previous chunk's conversion. Exits with 1 if a dataset falls short.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from env.mahjong.layout import read_layout
from env.mahjong.tasks.reach.spec import FACE_SETS, MAX_TILES
from env.mahjong.tools.runtime import PHYSICS, reach_cfg, session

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


def dataset_name(num_tiles: int, faces: str | None) -> str:
    """reach<NN>, or reach<NN>_<set> for a set in FACE_SETS."""
    return f"reach{num_tiles:02d}" + ("" if faces is None else f"_{faces}")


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


def record(
    num_tiles: int,
    chunk: Chunk,
    path: Path,
    envs: int,
    physics: str,
    device: str,
    faces: str | None = None,
    start_offset_deg: float = 0.0,
    perturb: bool = False,
) -> Recorded:
    """Record chunk's episodes into path."""
    # The policy's Newton imports pxr, which must wait for the session's Kit.
    from isaaclab.envs import ManagerBasedRLEnv

    from env.mahjong.recording import describe_files, record_plans, recorder_cfg
    from env.mahjong.scripted.bridge import make_policy
    from env.mahjong.scripted.rollout import rollout

    start = time.perf_counter()
    cfg = reach_cfg(
        num_tiles,
        num_envs=envs,
        physics=physics,
        device=device,
        seed=chunk.seed,
        faces=faces,
        start_offset_deg=start_offset_deg,
    )
    cfg.recorders = recorder_cfg(path)
    env = ManagerBasedRLEnv(cfg)
    try:
        describe_files(env, physics, perturb)
        layout = read_layout()
        policy = make_policy(env, layout, perturb)
        result = Recorded(build_s=time.perf_counter() - start)
        recorder = env.recorder_manager
        max_failed = math.ceil(MAX_FAILED_FRACTION * chunk.episodes)
        start = time.perf_counter()
        for step in rollout(env, layout, policy):
            result.planning_s += step.planning_s
            record_plans(env, policy, step.planned)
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


class Conversion:
    """Appending a file's successful episodes to a dataset, in the
    repository's uv environment, in the background."""

    def __init__(self, path: Path, root: Path, repo_id: str, max_episodes: int):
        self.path = path
        # fmt: off
        self.process = subprocess.Popen(
            [
                UV, "run", "--frozen", "--no-dev", "python",
                "-m", "data.isaaclab_to_lerobot", str(path),
                "--repo-id", repo_id, "--root", str(root),
                "--max-episodes", str(max_episodes),
            ],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        )
        # fmt: on

    def wait(self) -> float:
        """Wait for it to finish, then delete the file; returns how long it
        waited [s]."""
        start = time.perf_counter()
        if self.process.wait():
            raise subprocess.CalledProcessError(
                self.process.returncode, self.process.args
            )
        self.path.unlink()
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
    args = parser.parse_args()
    out = args.out.resolve()
    datasets = args.root.resolve() if args.root else None

    conversion: Conversion | None = None
    with session(args.physics, args.device):
        for n in args.num_tiles:
            name = dataset_name(n, args.faces)
            root = datasets / name if datasets else None
            done = dataset_episodes(root) if root else 0
            for chunk in chunks(done, args.episodes, args.chunk, args.seed):
                path = out / name / f"seed{chunk.seed}.hdf5"
                r = record(
                    n,
                    chunk,
                    path,
                    args.envs,
                    args.physics,
                    args.device,
                    args.faces,
                    args.start_offset_deg,
                    args.perturb,
                )
                size = path.stat().st_size / 1e9
                waiting_s = conversion.wait() if conversion else 0.0
                if root is not None:
                    repo_id = f"local/{root.parent.name}_{name}"
                    conversion = Conversion(path, root, repo_id, args.episodes)
                print(
                    f"[record] {name} chunk {chunk.index} seed {chunk.seed}: "
                    f"{r.succeeded} succeeded, {r.failed} failed, {size:.1f} GB; "
                    f"build {r.build_s:.0f} s, planning {r.planning_s:.0f} s, "
                    f"stepping {r.stepping_s:.0f} s, waiting {waiting_s:.0f} s",
                    flush=True,
                )
        if conversion is not None:
            conversion.wait()
        if datasets is not None and short_of(datasets, args):
            # Kit's shutdown ends the process with 0 itself, so a shortfall
            # has to skip it to reach the exit status.
            sys.stdout.flush()
            os._exit(1)


def short_of(datasets: Path, args: argparse.Namespace) -> bool:
    """Print each dataset's count of episodes; whether any falls short."""
    short = False
    for n in args.num_tiles:
        name = dataset_name(n, args.faces)
        held = dataset_episodes(datasets / name)
        print(f"[record] {datasets / name}: {held}/{args.episodes} episodes")
        short |= held < args.episodes
    return short


if __name__ == "__main__":
    main()
