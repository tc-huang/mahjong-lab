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

"""Check that serve.py --task tray lays out and runs the episodes record.py
recorded: replay each environment's first recorded episode's actions in the
served env, made from the file's seed, environments and start offset, and see
whether it starts from the recorded pose and succeeds again.

Runs in Isaac Lab's environment, on an HDF5 file of record.py --task tray:

    python -m mahjong_lab.scripts.replay_tray dataset/mahjong_v1_hdf5/tray01_red/seed<S>.hdf5 \\
        --faces red --physics isaacsim_physx --device cuda:0

An evaluation whose policies all fail could otherwise be the env's fault:
a layout, start pose or termination that differs from the recording's.
Prints each replayed environment's start-pose error and how its episode
ended, and exits with 1 unless every recorded success succeeds again.
"""

import argparse
import contextlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

from mahjong_lab.runtime import PHYSICS, outcome, session, task_cfg
from mahjong_lab.tasks.common.spec import FACE_SETS


def first_episodes(path: Path) -> tuple[dict, dict[int, dict]]:
    """The file's env_args and, per environment, its first episode's
    actions, first joint positions and recorded success."""
    with h5py.File(path, "r") as f:
        data = f["data"]
        meta = json.loads(data.attrs["env_args"])
        demos = {}
        for name in data:
            demo = data[name]
            _, env, episode = demo["episode"][()].ravel().tolist()
            if episode == 0:
                demos[int(env)] = {
                    "actions": demo["actions"][()],
                    "q0": demo["obs/joint_pos"][0],
                    "success": bool(demo.attrs.get("success", False)),
                }
    return meta, demos


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay recorded tray episodes.")
    parser.add_argument("hdf5", type=Path)
    parser.add_argument("--faces", choices=FACE_SETS, default="twos")
    parser.add_argument("--physics", choices=PHYSICS, default="isaacsim_physx")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    from mahjong_lab.tasks.tray.config.so101 import TASKS, task_id

    meta, demos = first_episodes(args.hdf5)
    (num_tiles,) = [n for n, f in TASKS if f == args.faces]
    num_envs = meta["sim_args"]["num_envs"]
    print(f"[replay] {len(demos)} first episodes, seed {meta['seed']}, {num_envs} envs")
    with session(args.physics, args.device):
        from isaaclab.envs import ManagerBasedRLEnv

        from mahjong_lab.scripts.serve import TrayVectorEnv

        cfg = task_cfg(
            task_id(num_tiles, args.faces),
            num_envs=num_envs,
            physics=args.physics,
            device=args.device,
            seed=meta["seed"],
            start_offset_deg=meta["start_offset_deg"],
        )
        with contextlib.closing(ManagerBasedRLEnv(cfg)) as env:
            served = TrayVectorEnv(env, stratify=False, first_batch=0, log=None)
            obs, _ = served.reset()
            for e, demo in sorted(demos.items()):
                off = np.degrees(np.abs(obs["agent_pos"][e] - demo["q0"]).max())
                print(f"[replay] env {e}: start pose off by {off:.3f} deg")
            ended: dict[int, tuple[str, int]] = {}
            action = obs["agent_pos"].copy()
            for t in range(served.max_steps):
                for e, demo in demos.items():
                    action[e] = demo["actions"][min(t, len(demo["actions"]) - 1)]
                obs, _, term, trunc, _ = served.step(action)
                for e in np.flatnonzero(term | trunc):
                    if int(e) in demos and int(e) not in ended:
                        ended[int(e)] = (outcome(env, int(e)), t + 1)
                if len(ended) == len(demos):
                    break
            successes = [e for e, demo in demos.items() if demo["success"]]
            for e, demo in sorted(demos.items()):
                how, steps = ended.get(e, ("not ended", -1))
                recorded = "success" if demo["success"] else "failure"
                print(
                    f"[replay] env {e}: recorded {recorded} in "
                    f"{len(demo['actions'])} steps, replayed {how} in {steps}"
                )
            again = sum(ended.get(e, ("",))[0] == "success" for e in successes)
            print(
                f"[replay] {again}/{len(successes)} recorded successes succeeded again"
            )
    sys.exit(0 if again == len(successes) else 1)


if __name__ == "__main__":
    main()
