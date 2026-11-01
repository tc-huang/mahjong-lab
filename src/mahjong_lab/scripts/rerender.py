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

"""Render a recorded episode's frames again from its scene, on any engine's
renderer, e.g. a PhysX dataset's episode on ovphysx's OVRTX.

Runs in Isaac Lab's environment, on a file src/data/export_scene.py wrote
from a dataset with scene.* features:

    python -m mahjong_lab.scripts.rerender scene.npz --out rerendered.npz \\
        --physics newton_mjwarp --device cpu

For each frame it writes the arm's base and joints and the laid-out tiles'
poses into one environment of the recording's task, the other tiles where
the task parks them, and renders the cameras without stepping the physics,
--rerenders times, as RTX keeps a history of the frames before. The file is
laid out as the input's, so scripts/analysis/compare_renders.py compares them.
Episodes whose arm, front_cam or tray moved (the tray task's scene moves)
are refused: their plan holds the moves, but they are not laid out again.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mahjong_lab.runtime import PHYSICS, session
from mahjong_lab.scripts.record import RecordOptions, create_env_cfg

MOVES = ("arm_shift", "arm_yaw", "cam_shift", "cam_turn", "tray_shift", "tray_yaw")
"""The plan's scene moves, which a rendered episode must not have."""


def as_torch(data) -> torch.Tensor:
    """An asset's or sensor's data as a tensor: Newton gives warp arrays."""
    return data.torch if hasattr(data, "torch") else data


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("scene", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rerenders", type=int, default=1)
    parser.add_argument("--physics", choices=PHYSICS, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    scene = dict(np.load(args.scene))
    moved = [m for m in MOVES if np.any(scene.get(f"plan_{m}", 0.0) != 0)]
    if moved:
        parser.error(f"the episode's scene moved ({', '.join(moved)})")
    env_args = json.loads(str(scene["env_args"]))
    faces = None if str(scene["faces"]) == "None" else str(scene["faces"])

    with session(args.physics, args.device):
        from isaaclab.envs import ManagerBasedRLEnv

        from mahjong_lab.assets import SO101_JOINTS

        cfg = create_env_cfg(
            int(scene["num_tiles"]),
            1,
            args.physics,
            args.device,
            int(scene["seed"]),
            RecordOptions(task=str(scene["task"]), faces=faces),
        )
        env = ManagerBasedRLEnv(cfg)
        robot, tiles = env.scene["robot"], env.scene["tiles"]
        joint_ids, _ = robot.find_joints(list(SO101_JOINTS), preserve_order=True)
        ids = torch.tensor([0], device=env.device)
        origin = env.scene.env_origins[0]
        laid = torch.as_tensor(scene["tile_index"], device=env.device)
        frames: dict[str, list[np.ndarray]] = {"front_cam": [], "gripper_cam": []}
        with torch.inference_mode():
            env.reset()
            park = as_torch(tiles.data.default_body_pose)[:1].clone()
            park[..., :3] += origin
            still_tiles = torch.zeros(1, park.shape[1], 6, device=env.device)
            still_joints = torch.zeros(1, len(joint_ids), device=env.device)
            for f in range(len(scene["joint_pos"])):
                q = torch.as_tensor(scene["joint_pos"][f], device=env.device)[None]
                robot.write_joint_position_to_sim_index(
                    position=q, joint_ids=joint_ids, env_ids=ids
                )
                robot.write_joint_velocity_to_sim_index(
                    velocity=still_joints, joint_ids=joint_ids, env_ids=ids
                )
                root = torch.as_tensor(scene["root_pose"][f], device=env.device).clone()
                root[:3] += origin
                robot.write_root_pose_to_sim_index(root_pose=root[None], env_ids=ids)
                poses = park.clone()
                laid_pose = torch.as_tensor(scene["tile_pose"][f], device=env.device)
                poses[0, laid] = laid_pose
                poses[0, laid, :3] += origin
                tiles.write_body_pose_to_sim_index(body_poses=poses, env_ids=ids)
                tiles.write_body_velocity_to_sim_index(
                    body_velocities=still_tiles, env_ids=ids
                )
                env.sim.forward()
                for _ in range(args.rerenders):
                    env.sim.render()
                env.scene.update(dt=env.step_dt)
                obs = env.observation_manager.compute()
                for cam, kept in frames.items():
                    kept.append(obs["images"][cam][0, ..., :3].cpu().numpy())
        env.close()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {
            **{cam: np.stack(v).astype(np.uint8) for cam, v in frames.items()},
            **{k: scene[k] for k in ("joint_pos", "tile_pos", "task", "faces")},
            **{k: scene[k] for k in ("num_tiles", "seed")},
            "physics": args.physics,
            "hold_steps": 0,
            "recorded_physics": env_args["physics"],
        }
        np.savez(args.out, **arrays)
        print(f"[rerender] {len(scene['joint_pos'])} frames to {args.out}", flush=True)


if __name__ == "__main__":
    main()
