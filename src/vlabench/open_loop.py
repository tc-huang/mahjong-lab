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

"""Run a served policy open loop on VLABench training episodes.

Feeds the frames of the episodes of VLABench's fine-tuning dataset whose
instruction contains --task to a LeRobot checkpoint, through the same
openpi_server.Policy that vlabench.openpi_server serves to the authors'
eval.py, and compares each predicted 10-step chunk with the demonstration's
next 10 actions:

- position: mean absolute error in cm, against holding the current state;
- gripper: how often open or closed agrees, at eval.py's 0.1 threshold;
- each Euler angle: the error wrapped to (-pi, pi], so a 2 pi difference is
  no error; and where the angle's delta from the state falls: near 0, near
  +-2 pi (the same orientation), or in between (another orientation). The
  demonstrations' deltas are only ever near 0 or near +-2 pi.

The observation is built as eval.py builds it, from the dataset's frames: the
three cameras, the 7-dimensional state and the instruction. Writes the
summary and the per-chunk numbers to --out as JSON.

Run with msgpack, src/ on the import path, a GPU and a Hugging Face token
that can read PaliGemma's tokenizer:

    PYTHONPATH=src uv run --no-dev --with msgpack python -m vlabench.open_loop \\
        --policy tc-huang/pi05_vlabench_mahjong --revision <commit> \\
        --task "Pick up the mahjong of 4 sou" --out open_loop.json
"""

import argparse
import json
from pathlib import Path

import av
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download

from vlabench.openpi_server import Policy

# The revision of VLABench's dataset that scripts/vlabench/ also pins.
REPO = "VLABench/vlabench_primitive_ft_lerobot_video"
REVISION = "9846a2f6bead3873251dc4fe3079359d57326b7c"
CAMERAS = ("image", "second_image", "wrist_image")
CHUNK = 10
ANGLES = {"roll": 3, "pitch": 4, "yaw": 5}
NEAR = 0.5


def fetch(raw: Path, task: str, limit: int | None) -> pd.DataFrame:
    snapshot_download(
        REPO,
        repo_type="dataset",
        revision=REVISION,
        local_dir=raw,
        allow_patterns=["meta/**", "data/**"],
        max_workers=16,
    )
    tasks = pd.read_parquet(raw / "meta/tasks.parquet")
    names = dict(zip(tasks["task_index"], tasks.index))
    frames = pd.concat(
        pd.read_parquet(f) for f in sorted((raw / "data").glob("*/*.parquet"))
    )
    frames = frames[frames["task_index"].map(names).str.contains(task, regex=False)]
    episodes = sorted(frames["episode_index"].unique())[:limit]
    if not episodes:
        raise SystemExit(f"No episode's instruction contains {task!r}")
    # Each episode has its own video file per camera at this revision.
    snapshot_download(
        REPO,
        repo_type="dataset",
        revision=REVISION,
        local_dir=raw,
        allow_patterns=[
            f"videos/{camera}/chunk-{e // 1000:03d}/file-{e % 1000:03d}.mp4"
            for e in episodes
            for camera in CAMERAS
        ],
        max_workers=16,
    )
    frames = frames[frames["episode_index"].isin(episodes)]
    frames["instruction"] = frames["task_index"].map(names)
    return frames.sort_values(["episode_index", "frame_index"])


def video(raw: Path, episode: int, camera: str) -> list[np.ndarray]:
    path = (
        raw
        / f"videos/{camera}/chunk-{episode // 1000:03d}/file-{episode % 1000:03d}.mp4"
    )
    with av.open(str(path)) as container:
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    return frames


def wrap(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def where(delta: np.ndarray) -> np.ndarray:
    """0 near 0, 1 near +-2 pi, 2 in between."""
    size = np.abs(delta)
    return np.where(size < NEAR, 0, np.where(size > 2 * np.pi - NEAR, 1, 2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--policy", required=True, help="checkpoint directory or Hub repo"
    )
    parser.add_argument("--revision", default=None, help="Hub revision of --policy")
    parser.add_argument("--task", required=True, help="text the instruction contains")
    parser.add_argument("--episodes", type=int, default=None, help="at most this many")
    parser.add_argument("--stride", type=int, default=5, help="frames between chunks")
    parser.add_argument("--raw", type=Path, default=Path("outputs/vlabench/dataset"))
    parser.add_argument("--out", type=Path, required=True, help="JSON to write")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    frames = fetch(args.raw, args.task, args.episodes)
    policy = Policy(args.policy, args.revision, args.device)
    chunks = []
    for episode, steps in frames.groupby("episode_index"):
        images = {c: video(args.raw, int(episode), c) for c in CAMERAS}
        states = np.stack(steps["state"].to_numpy()).astype(np.float64)
        actions = np.stack(steps["actions"].to_numpy()).astype(np.float64)
        instruction = steps["instruction"].iloc[0]
        for t in range(0, len(steps) - CHUNK, args.stride):
            obs = {f"observation/{c}": images[c][t] for c in CAMERAS}
            obs["observation/state"] = states[t]
            obs["prompt"] = instruction
            pred = policy.infer(obs)["actions"][:CHUNK]
            truth = actions[t : t + CHUNK]
            row = {
                "episode": int(episode),
                "frame": t,
                "position_cm": float(np.abs(pred[:, :3] - truth[:, :3]).mean() * 100),
                "hold_cm": float(np.abs(states[t, :3] - truth[:, :3]).mean() * 100),
                "gripper_agrees": float(
                    ((pred[:, 6] >= 0.1) == (truth[:, 6] >= 0.1)).mean()
                ),
            }
            for name, dim in ANGLES.items():
                row[f"{name}_error"] = float(
                    np.abs(wrap(pred[:, dim] - truth[:, dim])).mean()
                )
                row[f"{name}_policy"] = where(pred[:, dim] - states[t, dim]).tolist()
                row[f"{name}_demo"] = where(truth[:, dim] - states[t, dim]).tolist()
            chunks.append(row)

    table = pd.DataFrame(chunks)
    summary: dict = {
        "policy": args.policy,
        "revision": args.revision,
        "dataset": f"{REPO}@{REVISION}",
        "task": args.task,
        "episodes": int(table["episode"].nunique()),
        "chunks": len(table),
        "stride": args.stride,
        "seed": args.seed,
        "position_cm": table["position_cm"].mean(),
        "hold_cm": table["hold_cm"].mean(),
        "gripper_agrees": table["gripper_agrees"].mean(),
    }
    for name in ANGLES:
        summary[f"{name}_error_rad"] = table[f"{name}_error"].mean()
        for who in ("demo", "policy"):
            bins = np.concatenate(table[f"{name}_{who}"].to_numpy())
            summary[f"{name}_{who}_near_0"] = float((bins == 0).mean())
            summary[f"{name}_{who}_near_2pi"] = float((bins == 1).mean())
            summary[f"{name}_{who}_between"] = float((bins == 2).mean())
            summary[f"{name}_{who}_chunks_between"] = float(
                np.mean([2 in b for b in table[f"{name}_{who}"]])
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "chunks": chunks}, indent=1))
    for key, value in summary.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    main()
