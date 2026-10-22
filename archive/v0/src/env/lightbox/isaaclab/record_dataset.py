"""Record a task's LeRobot dataset of successful episodes, batch by batch.

Runs scripted.py --hdf5_file once per batch, each run a process of its own (Kit
launches once per process) with the next seed. Each batch's successful
episodes are then appended to the dataset at --root by
src/data/isaaclab_to_lerobot.py, in the repository's uv environment (LeRobot
does not install into Isaac Lab's), while the next batch records; the batch's
HDF5 files are then deleted. --example_hdf5 first copies one successful
episode, as Isaac Lab wrote it, into a file of its own. Stops recording once
the batches hold --episodes successful episodes, or after --max_batches.
E.g., on the GPU pod:

    cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.record_dataset \
        --task Mahjong-RackOne-SO101-v0 --num_envs 3 \
        --root dataset/mahjong_rack_one

Once the dataset holds --episodes, --push_to_hub pushes it to that Hub
repository with src/data/push_to_hub.py, also in the uv environment, with the
token in HF_TOKEN. Rerun with the same arguments to push a dataset already
recorded: it records nothing more.

Arguments it does not take go to scripted.py, e.g. physics=isaacsim_physx.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[4]
UV = shutil.which("uv") or str(Path.home() / ".local/bin/uv")


def total_episodes(root: Path) -> int:
    info = root / "meta" / "info.json"
    return json.loads(info.read_text())["total_episodes"] if info.exists() else 0


def num_episodes(hdf5: Path) -> int:
    if not hdf5.exists():
        return 0
    with h5py.File(hdf5, "r") as file:
        return len(file["data"])


def copy_gzipped(src: h5py.Group, dst: h5py.Group) -> None:
    """Copy src's tree into dst, its arrays gzipped as Isaac Lab's exports
    are by default."""
    dst.attrs.update(src.attrs)
    for key, item in src.items():
        if isinstance(item, h5py.Group):
            copy_gzipped(item, dst.create_group(key))
        else:
            out = dst.create_dataset(
                key, data=item[()], compression="gzip", compression_opts=2
            )
            out.attrs.update(item.attrs)


def save_example(hdf5: Path, example: Path) -> None:
    """Copy the file's first episode, with the file's attributes, into a
    file of Isaac Lab's layout holding only it."""
    example.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(hdf5, "r") as src, h5py.File(example, "w") as dst:
        dst.attrs.update(src.attrs)
        data = dst.create_group("data")
        data.attrs.update(src["data"].attrs)
        demo = src["data"][next(iter(src["data"]))]
        copy_gzipped(demo, data.create_group("demo_0"))
        data.attrs["total"] = len(demo["actions"])


class Conversion:
    """One batch's conversion, run in the background."""

    def __init__(self, hdf5: Path, repo_id: str, root: Path, episodes: int):
        self.hdf5 = hdf5
        self.start = time.monotonic()
        # fmt: off
        self.process = subprocess.Popen(
            [
                UV, "run", "--frozen", "--no-dev", "python",
                "-m", "data.isaaclab_to_lerobot", str(hdf5),
                "--repo-id", repo_id, "--root", str(root),
                "--max-episodes", str(episodes),
            ],
            cwd=ROOT,
        )
        # fmt: on

    def wait(self) -> None:
        if self.process.wait():
            raise subprocess.CalledProcessError(self.process.returncode, "conversion")
        self.hdf5.unlink(missing_ok=True)
        print(
            f"[record_dataset] converted {self.hdf5.name} in "
            f"{time.monotonic() - self.start:.0f} s",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", required=True)
    parser.add_argument("--num_envs", type=int, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo_id", default=None)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--first_seed", type=int, default=0)
    parser.add_argument("--max_batches", type=int, default=100)
    parser.add_argument("--example_hdf5", type=Path, default=None)
    parser.add_argument("--push_to_hub", metavar="REPO_ID", default=None)
    parser.add_argument("--hub_private", action="store_true")
    # A file, as lab.sh run splits its arguments on spaces.
    parser.add_argument("--hub_description_file", type=Path, default=None)
    args, scripted_args = parser.parse_known_args()
    root = args.root.resolve()
    repo_id = args.repo_id or f"local/{root.name}"
    raw = root.with_name(f"{root.name}_hdf5")

    recorded = total_episodes(root)
    conversion = None
    start = time.monotonic()
    for batch in range(args.max_batches):
        if recorded >= args.episodes:
            break
        seed = args.first_seed + batch
        hdf5 = raw / f"seed{seed}.hdf5"
        tic = time.monotonic()
        # fmt: off
        subprocess.run(
            [
                sys.executable, "-m", "env.lightbox.isaaclab.scripted",
                "--task", args.task, "--num_envs", str(args.num_envs),
                "--seed", str(seed), "--hdf5_file", str(hdf5), *scripted_args,
            ],
            check=True,
        )
        # fmt: on
        (raw / f"seed{seed}_failed.hdf5").unlink(missing_ok=True)
        succeeded = num_episodes(hdf5)
        recorded += succeeded
        size = hdf5.stat().st_size / 1e9 if hdf5.exists() else 0.0
        print(
            f"[record_dataset] seed {seed}: {succeeded}/{args.num_envs} succeeded, "
            f"{recorded}/{args.episodes} so far; recorded in "
            f"{time.monotonic() - tic:.0f} s; {hdf5.name} {size:.2f} GB",
            flush=True,
        )
        if succeeded and args.example_hdf5 and not args.example_hdf5.exists():
            save_example(hdf5, args.example_hdf5)
        if conversion is not None:
            conversion.wait()
        conversion = (
            Conversion(hdf5, repo_id, root, args.episodes) if succeeded else None
        )
    if conversion is not None:
        conversion.wait()
    if raw.exists() and not any(raw.iterdir()):
        raw.rmdir()
    done = total_episodes(root)
    print(
        f"[record_dataset] {args.task}: {done}/{args.episodes} episodes in {root} "
        f"after {time.monotonic() - start:.0f} s"
    )
    if done < args.episodes:
        sys.exit(1)
    if args.push_to_hub:
        push = [UV, "run", "--frozen", "--no-dev", "python", "-m", "data.push_to_hub"]
        push += [str(root), args.push_to_hub]
        if args.hub_private:
            push.append("--private")
        if args.hub_description_file:
            push += ["--description_file", str(args.hub_description_file.resolve())]
        subprocess.run(push, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
