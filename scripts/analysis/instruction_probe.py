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

"""Probe whether a language-conditioned LeRobot policy reads its instruction.

On one frame of some of a dataset's episodes, the first or --frame's, a
checkpoint predicts an action chunk three ways:

- as recorded, to compare with the recorded actions (open loop): a large
  error means the policy has not learned even its training data;
- with the instruction swapped for each of the dataset's other tasks, the
  frame left as it is;
- with the camera frames swapped for another episode's, which lays its tiles
  out differently, the instruction left as it is; this chunk is also
  compared with the other episode's recorded actions, which a policy that
  learned each layout's endpoint by heart reproduces.

A policy that reads its instruction moves its chunk's endpoint about as far
for another instruction as the recorded endpoints lie apart between
episodes; one that goes by the frames alone barely moves for another
instruction and moves that far for other frames instead. The policy's noise
is seeded alike for every prediction, so the predictions differ by their
inputs alone.

Angles are in degrees, as the datasets store the joints, each the mean over
the arm's joints, the action's dimensions but the last, the gripper.

    uv run python scripts/analysis/instruction_probe.py \\
        outputs/lerobot/<run>/checkpoints/020000/pretrained_model \\
        --dataset dataset/mahjong_isaac/reach_random \\
        --rename_map '{"observation.images.side_cam": "observation.images.camera1",
                       "observation.images.gripper_cam": "observation.images.camera2"}'
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

IMAGE_PREFIX = "observation.images."


def endpoint_change(a: np.ndarray, b: np.ndarray) -> float:
    """How far two chunks' last actions lie apart: the mean over the arm's
    joints, the dimensions but the last, of their absolute difference."""
    return float(np.abs(a[-1, :-1] - b[-1, :-1]).mean())


def open_loop_error(predicted: np.ndarray, recorded: np.ndarray) -> float:
    """The mean absolute difference over the chunk and the arm's joints."""
    return float(np.abs(predicted[:, :-1] - recorded[:, :-1]).mean())


def mean_pairwise_change(chunks: list[np.ndarray]) -> float:
    """endpoint_change() averaged over every pair of chunks."""
    return float(
        np.mean([endpoint_change(a, b) for a, b in itertools.combinations(chunks, 2)])
    )


def device_name(requested: str | None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Probe:
    """One checkpoint's predictions on a dataset's frames."""

    def __init__(
        self,
        checkpoint: Path,
        rename_map: dict[str, str],
        device: str,
        dtype: str | None = None,
    ):
        config = PreTrainedConfig.from_pretrained(checkpoint)
        config.device = device
        # e.g. bfloat16 for pi0.5, whose weights then load in bf16.
        if dtype:
            config.dtype = dtype
        # A run trained with torch.compile saves compile_model; probing
        # needs no compiling.
        if hasattr(config, "compile_model"):
            config.compile_model = False
        policy = get_policy_class(config.type).from_pretrained(
            checkpoint, config=config
        )
        self.policy = policy.to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            config,
            pretrained_path=str(checkpoint),
            preprocessor_overrides={
                "device_processor": {"device": device},
                "rename_observations_processor": {"rename_map": rename_map},
            },
        )

    def predict(self, frame: dict, task: str) -> np.ndarray:
        """The chunk, (steps, action dimensions), in the dataset's units."""
        batch = {
            key: value.unsqueeze(0) if torch.is_tensor(value) else value
            for key, value in frame.items()
            if key.startswith("observation.")
        }
        batch["task"] = [task]
        self.policy.reset()
        torch.manual_seed(0)
        with torch.no_grad():
            chunk = self.policy.predict_action_chunk(self.pre(batch))
        return self.post(chunk).squeeze(0).float().cpu().numpy()


def first_frames(
    dataset: LeRobotDataset, episodes: list[int], offset: int = 0
) -> dict[int, int]:
    starts = dataset.meta.episodes["dataset_from_index"]
    return {e: int(starts[e]) + offset for e in episodes}


def recorded_chunk(dataset: LeRobotDataset, start: int, steps: int) -> np.ndarray:
    rows = dataset.hf_dataset[start : start + steps]["action"]
    return np.stack([np.asarray(row) for row in rows])


def probe(
    probe_: Probe,
    dataset: LeRobotDataset,
    episodes: list[int],
    donor_offset: int,
    steps: int,
    frame_offset: int = 0,
) -> list[dict]:
    tasks = list(dataset.meta.tasks.index)
    starts = first_frames(dataset, episodes, frame_offset)
    rows = []
    for episode in episodes:
        frame = dataset[starts[episode]]
        task = frame["task"]
        predicted = probe_.predict(frame, task)
        steps_ = min(steps, len(predicted))
        recorded = recorded_chunk(dataset, starts[episode], steps_)
        others = [probe_.predict(frame, other) for other in tasks if other != task]
        donor_episode = (episode + donor_offset) % dataset.meta.total_episodes
        donor_start = (
            int(dataset.meta.episodes["dataset_from_index"][donor_episode])
            + frame_offset
        )
        donor = dataset[donor_start]
        swapped = dict(frame)
        for key in frame:
            if key.startswith(IMAGE_PREFIX):
                swapped[key] = donor[key]
        on_donor = probe_.predict(swapped, task)[:steps_]
        rows.append(
            {
                "episode": episode,
                "task": task,
                "open_loop_error_deg": open_loop_error(predicted[:steps_], recorded),
                "endpoint_error_deg": endpoint_change(predicted[:steps_], recorded),
                "other_instruction_deg": float(
                    np.mean([endpoint_change(o, predicted) for o in others])
                ),
                "other_frames_deg": endpoint_change(on_donor, predicted),
                "other_frames_to_their_endpoint_deg": endpoint_change(
                    on_donor, recorded_chunk(dataset, donor_start, steps_)
                ),
                "frames_from_episode": donor_episode,
            }
        )
    return rows


def controls(
    dataset: LeRobotDataset, episodes: list[int], steps: int, frame_offset: int = 0
) -> dict:
    """What the predictions are measured against: how far the recorded
    endpoints lie apart between the episodes, and how far their states do,
    which the probe leaves as they are; from the frame the probe predicts
    on."""
    starts = first_frames(dataset, episodes, frame_offset)
    chunks = [recorded_chunk(dataset, starts[e], steps) for e in episodes]
    states = np.stack(
        [
            np.asarray(dataset.hf_dataset[starts[e]]["observation.state"])
            for e in episodes
        ]
    )
    return {
        "recorded_endpoints_apart_deg": mean_pairwise_change(chunks),
        "first_states_apart_max_deg": float(
            (states[:, :-1].max(0) - states[:, :-1].min(0)).max()
        ),
    }


def summary(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if k.endswith("_deg")]
    return {
        key: {
            "mean": float(np.mean([r[key] for r in rows])),
            "min": float(np.min([r[key] for r in rows])),
            "max": float(np.max([r[key] for r in rows])),
        }
        for key in keys
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Probe whether a LeRobot policy reads its instruction."
    )
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--episodes", type=int, default=20, help="probe the first this many"
    )
    parser.add_argument(
        "--donor_offset",
        type=int,
        default=3,
        help="episode e takes its swapped frames from episode e + this",
    )
    parser.add_argument(
        "--frame",
        type=int,
        default=0,
        help="probe this frame of each episode, e.g. 1 where the first is stale",
    )
    parser.add_argument("--rename_map", type=json.loads, default={})
    parser.add_argument("--device")
    parser.add_argument("--out", type=Path, help="write the results as JSON")
    args = parser.parse_args()

    dataset = LeRobotDataset(f"local/{args.dataset.name}", root=args.dataset)
    episodes = list(range(min(args.episodes, dataset.meta.total_episodes)))
    device = device_name(args.device)
    results = {}
    for checkpoint in args.checkpoints:
        probe_ = Probe(checkpoint, args.rename_map, device)
        steps = probe_.policy.config.n_action_steps
        rows = probe(probe_, dataset, episodes, args.donor_offset, steps, args.frame)
        results[str(checkpoint)] = {
            "rows": rows,
            "summary": summary(rows),
            "controls": controls(dataset, episodes, steps, args.frame),
            "steps": steps,
        }
        print(f"== {checkpoint}")
        for row in rows:
            print(
                f"{row['episode']:3d} {row['task'][:48]:48s}"
                f" open loop {row['open_loop_error_deg']:5.2f}"
                f"  endpoint {row['endpoint_error_deg']:5.2f}"
                f"  other instruction {row['other_instruction_deg']:5.2f}"
                f"  other frames {row['other_frames_deg']:5.2f}"
                f" (to theirs {row['other_frames_to_their_endpoint_deg']:5.2f})"
            )
        for key, value in results[str(checkpoint)]["summary"].items():
            print(
                f"{key}: mean {value['mean']:.2f}, {value['min']:.2f} to {value['max']:.2f}"
            )
        for key, value in results[str(checkpoint)]["controls"].items():
            print(f"{key}: {value:.2f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
