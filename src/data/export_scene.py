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

"""Export one episode of a dataset isaaclab_to_lerobot.py made with scene.*
features to a file mahjong_lab.scripts.rerender renders again in Isaac Lab's
environment, which LeRobot does not install into.

The file is laid out as mahjong_lab.scripts.capture_scene's are, so
scripts/analysis/compare_renders.py compares it with the render: the dataset's
frames, a camera's by its name, decoded from its videos, the joints
(joint_pos, radians) and the laid-out tiles' positions (tile_pos), with
the recording's physics, task, faces, number of tiles and seed. It also
holds what rerender.py lays out: root_pose, tile_pose, tile_index and
every scene.plan.<name> as plan_<name>, and env_args, the recordings'
(meta/isaaclab_env_args.json). --every keeps every N-th frame.

    uv run python -m data.export_scene dataset/<name> --episode 3 --out <file>.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np
from lerobot.datasets import LeRobotDataset

from data.isaaclab_to_lerobot import ENV_ARGS


def export(root: Path, episode: int, every: int = 1) -> dict:
    """The arrays of the file for the dataset at root's episode."""
    meta_path = root / "meta" / ENV_ARGS
    if not meta_path.exists():
        raise ValueError(f"{root} has no {ENV_ARGS}: it was made without a scene")
    env_args = json.loads(meta_path.read_text())
    dataset = LeRobotDataset(f"local/{root.name}", root=root)
    row = dataset.meta.episodes[episode]
    indices = range(row["dataset_from_index"], row["dataset_to_index"], every)
    frames = [dataset[i] for i in indices]

    def stack(key: str) -> np.ndarray:
        return np.stack([frame[key].numpy() for frame in frames])

    def image(key: str) -> np.ndarray:
        rgb = stack(f"observation.images.{key}").transpose(0, 2, 3, 1)
        return np.round(rgb * 255).astype(np.uint8)

    plans = [key for key in dataset.meta.features if key.startswith("scene.plan.")]
    tile_pose = stack("scene.tile_pose")
    return {
        **{camera: image(camera) for camera in env_args["cameras"]},
        "joint_pos": stack("scene.joint_pos"),
        "tile_pos": tile_pose[..., :3],
        "root_pose": stack("scene.root_pose"),
        "tile_pose": tile_pose,
        "tile_index": stack("scene.tile_index")[0],
        **{f"plan_{k.removeprefix('scene.plan.')}": stack(k)[0] for k in plans},
        "physics": env_args["physics"],
        "task": env_args["kind"],
        "faces": str(env_args["faces"]),
        "num_tiles": env_args["num_tiles"],
        "seed": int(stack("scene.episode")[0, 0]),
        "hold_steps": 0,
        "env_args": json.dumps(env_args),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    arrays = export(args.root, args.episode, args.every)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **arrays)
    print(f"[export] {len(arrays['joint_pos'])} frames to {args.out}")


if __name__ == "__main__":
    main()
