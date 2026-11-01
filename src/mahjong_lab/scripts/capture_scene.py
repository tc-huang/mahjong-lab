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

"""Capture both cameras' frames of laid-out episodes held still, with the
arm's joints and every tile's pose, to compare engines' renders of one scene.

Runs in Isaac Lab's environment, once per engine, e.g. on the GPU host:

    python -m mahjong_lab.scripts.capture_scene --task tray --faces twos \\
        --num-envs 16 --resets 4 --out outputs/scenes/tray_physx.npz \\
        --physics isaacsim_physx --device cuda:0

Each reset lays every environment's episode out as record.py's task and
--faces do, from --seed, which keeps the layouts apart from the
recordings' and the evaluations'. The arm then holds the pose it starts in
for --hold-steps control steps, and the last step's frames are kept: RTX
shows the episode before for about 10 frames after a reset
(docs/recording.md), and a still scene lets its history settle. Recorded
episodes cannot stand in for this: files recorded before 2026-10-29 hold
no tile_pose, as Isaac Lab's InteractiveScene.get_state leaves out rigid
object collections, the tiles.

scripts/analysis/compare_renders.py compares two engines' files.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from mahjong_lab.runtime import PHYSICS, session
from mahjong_lab.scripts.record import REGISTERED, RecordOptions, create_env_cfg
from mahjong_lab.tasks.common.spec import FACE_SETS


def as_torch(data) -> torch.Tensor:
    """A sensor's or asset's data as a tensor: Newton gives warp arrays."""
    return data.torch if hasattr(data, "torch") else data


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", choices=("reach", *REGISTERED), default="tray")
    parser.add_argument("--faces", choices=FACE_SETS, default=None)
    parser.add_argument("--num-tiles", type=int, default=None, help="the reach task's")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--resets", type=int, default=4)
    parser.add_argument("--hold-steps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=5_000_000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--physics", choices=PHYSICS, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.task in REGISTERED:
        if args.num_tiles is not None:
            parser.error(f"the {args.task} task's --faces picks its number of tiles")
        faces = args.faces or REGISTERED[args.task][0][1]
        tiles = [n for n, f in REGISTERED[args.task] if f == faces]
        if not tiles:
            parser.error(f"no {args.task} task lays out the {faces} set")
        args.num_tiles, args.faces = tiles[0], faces
    elif args.num_tiles is None:
        parser.error("the reach task needs --num-tiles")
    if args.hold_steps < 1:
        parser.error("--hold-steps takes 1 or more")

    with session(args.physics, args.device):
        from isaaclab.envs import ManagerBasedRLEnv

        cfg = create_env_cfg(
            args.num_tiles,
            args.num_envs,
            args.physics,
            args.device,
            args.seed,
            RecordOptions(task=args.task, faces=args.faces),
        )
        env = ManagerBasedRLEnv(cfg)
        robot, tiles = env.scene["robot"], env.scene["tiles"]
        kept: dict[str, list[np.ndarray]] = {
            "front_cam": [],
            "gripper_cam": [],
            "joint_pos": [],
            "tile_pos": [],
            "tile_quat": [],
        }
        with torch.inference_mode():
            for reset in range(args.resets):
                obs, _ = env.reset()
                hold = obs["policy"].clone()
                for _ in range(args.hold_steps):
                    obs, *_ = env.step(hold)
                for cam in ("front_cam", "gripper_cam"):
                    kept[cam].append(obs["images"][cam][..., :3].cpu().numpy())
                kept["joint_pos"].append(as_torch(robot.data.joint_pos).cpu().numpy())
                kept["tile_pos"].append(
                    (
                        as_torch(tiles.data.body_link_pos_w)
                        - env.scene.env_origins[:, None]
                    )
                    .cpu()
                    .numpy()
                )
                kept["tile_quat"].append(
                    as_torch(tiles.data.body_link_quat_w).cpu().numpy()
                )
                print(f"[capture] reset {reset + 1} of {args.resets}", flush=True)
        env.close()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.out,
            **{k: np.concatenate(v) for k, v in kept.items()},
            physics=args.physics,
            task=args.task,
            faces=str(args.faces),
            num_tiles=args.num_tiles,
            seed=args.seed,
            hold_steps=args.hold_steps,
        )
        print(f"[capture] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
