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

"""Probe how closely a LeRobot policy reproduces its pick-and-place training
data, open loop, phase by phase.

Every few frames of some of a dataset's episodes, a checkpoint predicts an
action chunk from the recorded frame, as instruction_probe's Probe does,
and the chunk's first steps, those an evaluation runs before predicting
again, are compared with the recorded actions. Each frame falls in a phase
by where it lies against the grasp, the first frame whose recorded gripper
action has closed past halfway: approach before it, grasp around it,
carry_place after it. Frames shortly before the grasp also give the aim, how
far the chunk's arm pose at the grasp lies from the recorded one.

A policy whose errors here are small but which still misses in closed loop
has learned its demonstrations and fails once it strays off them; one whose
errors are large has not learned them. Holding the arm at its recorded state
is the control.

--ablate asks what the predictions rest on, at the approach's frames, where
only the cameras show where the tile lies: the chunk is predicted again with
the camera frames and instruction of another episode's same frame, which
lays its tiles elsewhere, the state left as it is, and again with noise of
STATE_NOISE_DEG on the arm's state. The instruction goes with the frames as,
among several tiles, it is what picks the other episode's target out. Each chunk's last step that both
episodes reach is compared. A policy that finds the tile by sight moves its
chunk about as far for the other frames as the two episodes' recorded
actions lie apart (image_share near 1), toward the other episode's; one that
goes by its state and the trajectories it learned barely moves (near 0).
The first frames, where both arms rest near the same pose, isolate the
tile's position best.

Angles are in degrees, as the datasets store the joints; the arm is the
action's dimensions but the last, the gripper (0 to 100).

    uv run python -m analysis.grasp_probe tc-huang/act_mahjong_v1_tray01_red_200k \\
        --revision step-200000 --dataset tc-huang/mahjong_v1_tray01_red \\
        --out outputs/offline/act200k
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from lerobot.datasets import LeRobotDataset

from analysis.instruction_probe import IMAGE_PREFIX, Probe, device_name

PHASES = ("approach", "grasp", "carry_place")
GRASP_WINDOW = 15
"""Frames either side of the grasp in its phase."""
AIM_HORIZON = 45
"""Frames before the grasp whose chunk's pose at the grasp is its aim."""
DONOR_OFFSET = 3
"""--ablate takes episode i's swapped frames from the i + this-th probed."""
STATE_NOISE_DEG = 1.0
"""--ablate's standard deviation of the noise on each arm joint's state."""


def grasp_frame(gripper: np.ndarray) -> int:
    """The first frame whose gripper action has closed past halfway from its
    first value to its least, or -1 if it never closes."""
    closed = np.flatnonzero(gripper < gripper[0] - 0.5 * (gripper[0] - gripper.min()))
    return int(closed[0]) if len(closed) else -1


def phase(t: int, grasp: int) -> str:
    if t < grasp - GRASP_WINDOW:
        return "approach"
    return "grasp" if t <= grasp + GRASP_WINDOW else "carry_place"


def aim_error(
    chunk: np.ndarray, actions: np.ndarray, t: int, grasp: int
) -> np.ndarray | None:
    """Each arm joint's absolute error of the chunk predicted at frame t at
    the grasp, if the chunk reaches it from shortly before."""
    ahead = grasp - t
    if grasp < 0 or not 0 < ahead < min(len(chunk), AIM_HORIZON):
        return None
    return np.abs(chunk[ahead, :-1] - actions[grasp, :-1])


def recorded(dataset: LeRobotDataset) -> pd.DataFrame:
    """The dataset's actions and states, from its parquet files, which hold
    every episode whatever the dataset selects."""
    return pd.concat(
        pd.read_parquet(
            p, columns=["episode_index", "frame_index", "action", "observation.state"]
        )
        for p in sorted((dataset.root / "data").rglob("*.parquet"))
    )


@dataclass
class Episode:
    index: int
    base: int
    """Its first frame's index in the dataset of the selected episodes."""
    actions: np.ndarray
    states: np.ndarray
    grasp: int


def load_episodes(dataset: LeRobotDataset, episodes: list[int]) -> list[Episode]:
    table = recorded(dataset)
    starts = dataset.meta.episodes["dataset_from_index"]
    ends = dataset.meta.episodes["dataset_to_index"]
    out = []
    # dataset[i] counts the selected episodes' frames only, in order.
    base = 0
    for episode in episodes:
        frames = table[table["episode_index"] == episode].sort_values("frame_index")
        actions = np.stack(frames["action"].to_numpy()).astype(np.float32)
        states = np.stack(frames["observation.state"].to_numpy()).astype(np.float32)
        n = int(ends[episode]) - int(starts[episode])
        assert len(actions) == n, (episode, len(actions), n)
        out.append(Episode(episode, base, actions, states, grasp_frame(actions[:, -1])))
        base += n
    return out


def arm_change(a: np.ndarray, b: np.ndarray) -> float:
    """The mean absolute difference over the arm's joints."""
    return float(np.abs(a[:-1] - b[:-1]).mean())


def ablate(
    probe_: Probe,
    dataset: LeRobotDataset,
    frame: dict,
    chunk: np.ndarray,
    own: Episode,
    donor: Episode,
    t: int,
    rng: np.random.Generator,
) -> dict:
    """How far the chunk's end moves for the donor's camera frames and for
    noise on the state, against how far the two episodes' recorded actions
    lie apart there."""
    t_donor = min(t, len(donor.actions) - 1)
    other = dataset[donor.base + t_donor]
    swapped = {
        k: other[k] if k.startswith(IMAGE_PREFIX) else v for k, v in frame.items()
    }
    noisy = dict(frame)
    state = frame["observation.state"].clone()
    noise = rng.normal(0.0, STATE_NOISE_DEG, len(state) - 1)
    state[:-1] += torch.as_tensor(noise, dtype=state.dtype)
    noisy["observation.state"] = state
    on_swapped = probe_.predict(swapped, other["task"])
    on_noisy = probe_.predict(noisy, frame["task"])
    h = min(len(chunk), len(own.actions) - t, len(donor.actions) - t_donor) - 1
    mine, theirs = own.actions[t + h], donor.actions[t_donor + h]
    return {
        "image_change_deg": arm_change(on_swapped[h], chunk[h]),
        "state_noise_change_deg": arm_change(on_noisy[h], chunk[h]),
        "recorded_apart_deg": arm_change(theirs, mine),
        "swapped_to_theirs_deg": arm_change(on_swapped[h], theirs),
        "swapped_to_mine_deg": arm_change(on_swapped[h], mine),
    }


def probe(
    probe_: Probe,
    dataset: LeRobotDataset,
    episodes: list[int],
    stride: int,
    steps: int,
    ablating: bool = False,
) -> list[dict]:
    loaded = load_episodes(dataset, episodes)
    rng = np.random.default_rng(0)
    rows = []
    for i, ep in enumerate(loaded):
        n = len(ep.actions)
        for t in range(0, n - 1, stride):
            frame = dataset[ep.base + t]
            chunk = probe_.predict(frame, frame["task"])
            k = min(steps, n - t, len(chunk))
            aim = aim_error(chunk, ep.actions, t, ep.grasp)
            row = {
                "episode": ep.index,
                "frame": t,
                "grasp": ep.grasp,
                "phase": phase(t, ep.grasp),
                "error_deg": np.abs(chunk[:k] - ep.actions[t : t + k]).mean(0).tolist(),
                "hold_error_deg": np.abs(ep.states[t] - ep.actions[t : t + k])
                .mean(0)
                .tolist(),
                "aim_error_deg": None if aim is None else aim.tolist(),
            }
            if ablating and row["phase"] == "approach":
                donor = loaded[(i + DONOR_OFFSET) % len(loaded)]
                row["ablation"] = ablate(
                    probe_, dataset, frame, chunk, ep, donor, t, rng
                )
            rows.append(row)
    return rows


def ablation_summary(rows: list[dict]) -> dict:
    out = {}
    for name, chosen in (
        ("first_frames", [r for r in rows if "ablation" in r and r["frame"] == 0]),
        ("approach", [r for r in rows if "ablation" in r]),
    ):
        if not chosen:
            continue
        a = {
            k: np.array([r["ablation"][k] for r in chosen])
            for k in chosen[0]["ablation"]
        }
        out[name] = {
            "frames": len(chosen),
            **{k: float(v.mean()) for k, v in a.items()},
            "image_share": float(
                a["image_change_deg"].mean() / a["recorded_apart_deg"].mean()
            ),
            "toward_theirs": float(
                (a["swapped_to_theirs_deg"] < a["swapped_to_mine_deg"]).mean()
            ),
        }
    return out


def summary(rows: list[dict]) -> dict:
    """Each phase's mean errors over the arm's joints, and the aim's."""
    out = {}
    for name in (*PHASES, "all"):
        chosen = [r for r in rows if name in ("all", r["phase"])]
        if not chosen:
            continue
        error = np.array([r["error_deg"] for r in chosen])[:, :-1]
        hold = np.array([r["hold_error_deg"] for r in chosen])[:, :-1]
        out[name] = {
            "frames": len(chosen),
            "arm_mean_deg": float(error.mean()),
            "arm_p90_deg": float(np.percentile(error.mean(1), 90)),
            "per_joint_deg": error.mean(0).round(2).tolist(),
            "hold_arm_mean_deg": float(hold.mean()),
        }
    aims = np.array([r["aim_error_deg"] for r in rows if r["aim_error_deg"]])
    if len(aims):
        out["aim"] = {
            "frames": len(aims),
            "arm_mean_deg": float(aims.mean()),
            "worst_joint_p90_deg": float(np.percentile(aims.max(1), 90)),
            "per_joint_deg": aims.mean(0).round(2).tolist(),
        }
    out.update({f"ablation_{k}": v for k, v in ablation_summary(rows).items()})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Probe a LeRobot policy open loop on its training data."
    )
    parser.add_argument("checkpoint", help="a pretrained_model directory or Hub repo")
    parser.add_argument("--revision", help="the Hub repo's branch, e.g. step-200000")
    parser.add_argument(
        "--dataset", required=True, help="a local dataset directory or Hub repo"
    )
    parser.add_argument("--episodes", type=int, default=20, help="the first this many")
    parser.add_argument(
        "--stride", type=int, default=5, help="probe every this many frames"
    )
    parser.add_argument(
        "--steps", type=int, default=10, help="chunk steps compared, as evaluated"
    )
    parser.add_argument(
        "--ablate", action="store_true", help="also swap frames and perturb the state"
    )
    parser.add_argument("--dtype", help="e.g. bfloat16 for pi0.5")
    parser.add_argument("--device")
    parser.add_argument(
        "--out", type=Path, help="write rows.jsonl and summary.json here"
    )
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        checkpoint = Path(snapshot_download(args.checkpoint, revision=args.revision))
    episodes = list(range(args.episodes))
    if Path(args.dataset).exists():
        root = Path(args.dataset)
        dataset = LeRobotDataset(f"local/{root.name}", root=root, episodes=episodes)
    else:
        dataset = LeRobotDataset(args.dataset, episodes=episodes)
    probe_ = Probe(checkpoint, {}, device_name(args.device), dtype=args.dtype)
    rows = probe(probe_, dataset, episodes, args.stride, args.steps, args.ablate)
    result = summary(rows)
    for name, value in result.items():
        print(name, json.dumps(value))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "rows.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
        (args.out / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
