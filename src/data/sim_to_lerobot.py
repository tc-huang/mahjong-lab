"""Convert episodes from env.lightbox.newton.record_pick_place into a LeRobot dataset.

Joint positions follow the LeRobot SO-101 follower with use_degrees=True, the
default since LeRobot v0.5.0: the five arm joints in degrees and the gripper
on 0 to 100 across its joint range. The simulator's zero pose need not match
the real arm's calibrated zero, which is the middle of each joint's range.

The dataset is only written to disk; nothing is pushed to the Hub.

scripts/real/rollout_sim_lens.py imports this in its own PEP 723
environment, so keep its imports to what that header installs.
"""

import argparse
from pathlib import Path

import numpy as np
from lerobot.datasets import LeRobotDataset

ROOT = Path(__file__).resolve().parents[2]
ROBOT_TYPE = "so101_follower"


def to_lerobot_units(q: np.ndarray, gripper_range: np.ndarray) -> np.ndarray:
    """Joint positions (..., 6) in radians to LeRobot SO-101 units."""
    out = np.degrees(q)
    low, high = gripper_range
    out[..., 5] = np.clip((q[..., 5] - low) / (high - low) * 100.0, 0.0, 100.0)
    return out.astype(np.float32)


def from_lerobot_units(values: np.ndarray, gripper_range: np.ndarray) -> np.ndarray:
    """Undo to_lerobot_units(), the gripper clipped to its range as there."""
    out = np.radians(values)
    low, high = gripper_range
    out[..., 5] = low + np.clip(values[..., 5], 0.0, 100.0) / 100.0 * (high - low)
    return out.astype(np.float32)


def lerobot_features(joint_names, image_shapes: dict[str, tuple]) -> dict:
    """The dataset's features: joint positions as state and action, and a
    video per camera of image_shapes, camera name to (height, width, 3)."""
    names = [f"{joint}.pos" for joint in joint_names]
    joints = {"dtype": "float32", "shape": (len(names),), "names": names}
    feats: dict[str, dict] = {"observation.state": joints, "action": dict(joints)}
    for camera, shape in image_shapes.items():
        feats[f"observation.images.{camera}"] = {
            "dtype": "video",
            "shape": tuple(shape),
            "names": ["height", "width", "channels"],
        }
    return feats


def features(episode: np.lib.npyio.NpzFile) -> dict:
    return lerobot_features(
        episode["joint_names"],
        {
            key.removeprefix("image_"): episode[key].shape[1:]
            for key in episode.files
            if key.startswith("image_")
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "raw_dir", type=Path, nargs="?", default=ROOT / "dataset/sim_raw/pick_place"
    )
    parser.add_argument("--repo-id", default="local/so101_pick_place_sim")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--include-failed", action="store_true")
    parser.add_argument(
        "--streaming-encoding",
        action="store_true",
        help="encode videos as frames are added, without writing PNG images first",
    )
    args = parser.parse_args()
    root = args.root or ROOT / "dataset" / args.repo_id.split("/")[-1]

    paths = sorted(args.raw_dir.glob("*.npz"))
    if not paths:
        raise SystemExit(f"no episodes in {args.raw_dir}")
    with np.load(paths[0]) as first:
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id,
            fps=int(first["fps"]),
            features=features(first),
            root=root,
            robot_type=ROBOT_TYPE,
            streaming_encoding=args.streaming_encoding,
        )
    saved = 0
    for path in paths:
        with np.load(path) as episode:
            if not (episode["success"] or args.include_failed):
                print(f"skip {path.name}: failed")
                continue
            gripper_range = episode["joint_range"][5]
            state = to_lerobot_units(episode["state"], gripper_range)
            action = to_lerobot_units(episode["action"], gripper_range)
            images = {
                f"observation.images.{key.removeprefix('image_')}": episode[key]
                for key in episode.files
                if key.startswith("image_")
            }
            task = str(episode["task"])
            for t in range(len(state)):
                dataset.add_frame(
                    {
                        "observation.state": state[t],
                        "action": action[t],
                        **{key: frames[t] for key, frames in images.items()},
                        "task": task,
                    }
                )
            dataset.save_episode()
            saved += 1
            print(f"saved {path.name}: {len(state)} frames")
    dataset.finalize()
    print(f"{saved} episodes in {root}")


if __name__ == "__main__":
    main()
