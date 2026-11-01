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

"""Capture front_cam frames of laid-out pads, with where each tile is in them.

Runs in Isaac Lab's environment, e.g. on the GPU pod:

    python -m mahjong_lab.scripts.capture_faces --num-tiles 17 --num-envs 32 \\
        --resets 20 --out outputs/faces/front_cam.npz \\
        --physics isaacsim_physx --device cuda:0

Each reset lays every environment's pad out as the task does, from
episode_rng(--seed, environment, episode); one control step holding the arm
at rest then renders it. The file holds the frames (frames, uint8), each
tile's face (faces, index into faces()), the pixel its face's center projects
to (pixels, u right and v down) and its distance from the camera (depth_m).
--faces lays out one tile of each face in that FACE_SETS set instead.
scripts/analysis/face_probe.py asks whether pi0.5's vision encoder tells the faces apart
there.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from mahjong_lab.runtime import PHYSICS, reach_cfg, session
from mahjong_lab.tasks.common.spec import FACE_SETS


def as_torch(data) -> torch.Tensor:
    """A camera's data as a tensor: Newton's renderer gives warp arrays."""
    return data.torch if hasattr(data, "torch") else data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-tiles", type=int, default=17)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--resets", type=int, default=20)
    parser.add_argument("--faces", choices=FACE_SETS, default=None)
    parser.add_argument("--seed", type=int, default=3_000_000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--physics", choices=PHYSICS, default="isaacsim_physx")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    with session(args.physics, args.device):
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab.utils.math import matrix_from_quat

        from mahjong_lab.faces import index
        from mahjong_lab.layout import read_layout
        from mahjong_lab.tasks.common.mdp.events import episode_term

        cfg = reach_cfg(
            args.num_tiles,
            num_envs=args.num_envs,
            physics=args.physics,
            device=args.device,
            seed=args.seed,
            faces=args.faces,
        )
        env = ManagerBasedRLEnv(cfg)
        term = episode_term(env)
        tiles, camera = env.scene["tiles"], env.scene["front_cam"]
        face_of = [index(name.rsplit("_", 1)[0]) for name in tiles.body_names]
        top = read_layout().tile_size[2] / 2
        frames, faces, pixels, depths = [], [], [], []
        with torch.inference_mode():
            for reset in range(args.resets):
                obs, _ = env.reset()
                hold = obs["policy"].clone()
                obs, *_ = env.step(hold)
                on_pad = term.on_pad
                pos = torch.gather(
                    tiles.data.body_link_pos_w.torch,
                    1,
                    on_pad[..., None].expand(-1, -1, 3),
                )
                quat = torch.gather(
                    tiles.data.body_link_quat_w.torch,
                    1,
                    on_pad[..., None].expand(-1, -1, 4),
                )
                center = pos + matrix_from_quat(quat)[..., :, 2] * top
                # The ROS camera frame: x right, y down, z forward.
                cam_rot = matrix_from_quat(as_torch(camera.data.quat_w_ros))
                cam_pos = as_torch(camera.data.pos_w)
                local = torch.einsum("eji,etj->eti", cam_rot, center - cam_pos[:, None])
                k = as_torch(camera.data.intrinsic_matrices)
                u = k[:, None, 0, 0] * local[..., 0] / local[..., 2] + k[:, None, 0, 2]
                v = k[:, None, 1, 1] * local[..., 1] / local[..., 2] + k[:, None, 1, 2]
                frames.append(obs["images"]["front_cam"][..., :3].cpu().numpy())
                faces.append(np.array(face_of)[on_pad.cpu().numpy()])
                pixels.append(torch.stack([u, v], dim=-1).cpu().numpy())
                depths.append(local[..., 2].cpu().numpy())
                print(f"[capture] reset {reset + 1} of {args.resets}")
        env.close()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.out,
            frames=np.concatenate(frames).astype(np.uint8),
            faces=np.concatenate(faces),
            pixels=np.concatenate(pixels).astype(np.float32),
            depth_m=np.concatenate(depths).astype(np.float32),
        )
        print(f"[capture] wrote {args.out}")


if __name__ == "__main__":
    main()
