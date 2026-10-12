"""Probe how closely a LeRobot policy reproduces its pick-and-place training
data, open loop, phase by phase.

Every few frames of some of a dataset's episodes, a checkpoint predicts an
action chunk from the recorded frame, as instruction_probe.py's Probe does,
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

Angles are in degrees, as the datasets store the joints; the arm is the
action's dimensions but the last, the gripper (0 to 100).

    uv run python src/grasp_probe.py tc-huang/act_mahjong_v1_tray01_red_200k \\
        --revision step-200000 --dataset tc-huang/mahjong_v1_tray01_red \\
        --out outputs/offline/act200k
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from lerobot.datasets import LeRobotDataset

from instruction_probe import Probe, device_name

PHASES = ("approach", "grasp", "carry_place")
GRASP_WINDOW = 15
"""Frames either side of the grasp in its phase."""
AIM_HORIZON = 45
"""Frames before the grasp whose chunk's pose at the grasp is its aim."""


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


def probe(
    probe_: Probe, dataset: LeRobotDataset, episodes: list[int], stride: int, steps: int
) -> list[dict]:
    table = recorded(dataset)
    starts = dataset.meta.episodes["dataset_from_index"]
    ends = dataset.meta.episodes["dataset_to_index"]
    rows = []
    # dataset[i] counts the selected episodes' frames only, in order.
    base = 0
    for episode in episodes:
        frames = table[table["episode_index"] == episode].sort_values("frame_index")
        actions = np.stack(frames["action"].to_numpy()).astype(np.float32)
        states = np.stack(frames["observation.state"].to_numpy()).astype(np.float32)
        n = int(ends[episode]) - int(starts[episode])
        assert len(actions) == n, (episode, len(actions), n)
        grasp = grasp_frame(actions[:, -1])
        for t in range(0, n - 1, stride):
            frame = dataset[base + t]
            chunk = probe_.predict(frame, frame["task"])
            k = min(steps, n - t, len(chunk))
            aim = aim_error(chunk, actions, t, grasp)
            rows.append(
                {
                    "episode": episode,
                    "frame": t,
                    "grasp": grasp,
                    "phase": phase(t, grasp),
                    "error_deg": np.abs(chunk[:k] - actions[t : t + k])
                    .mean(0)
                    .tolist(),
                    "hold_error_deg": np.abs(states[t] - actions[t : t + k])
                    .mean(0)
                    .tolist(),
                    "aim_error_deg": None if aim is None else aim.tolist(),
                }
            )
        base += n
    return rows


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
    rows = probe(probe_, dataset, episodes, args.stride, args.steps)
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
