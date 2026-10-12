"""List the training anchors where a perturbed tray demonstration waits at a
hover before its descent, for lerobot-train to leave out.

The tray pushes (src/env/mahjong/scripted/perturbation.py) hold the arm's
action at the hover before the pick's and the place's descent while the arm
is pushed off and comes back, 1 to 4 s; unpushed, the arm goes on down as it
arrives. How long it waits shows neither in the frame nor in the state, so a
policy at the hover learns that the descent comes some frames later, every
time it asks: pi0.5 trained on tc-huang/mahjong_v1_tray07_twos_dart held
over the tile in all 84 evaluation episodes (experiments/mahjong).

An anchor is left out when the arm's state lies within TOLERANCE_DEG of the
state the descent starts from, every arm joint, and the descent starts more
than KEEP_FRAMES later. The pushed-off frames, the way back, stay: there
the state shows the arm off the hover. --whole-hover leaves them out too,
every frame of the held hover that waits more than --keep frames: trained
without the waits at the hover's state alone, pi0.5 went down from the
recorded hover offline but still held over the tile in closed loop, where
its frames may show it off the hover as a push does. The descents are found from the
actions: the pick's ends where the gripper closes, the place's where it
opens again, each the moving run of arm actions before the arm holds for
the gripper. A place hover without a push has no held run, and the
descent found then starts with the carry; the lift's short hold before
it, the same in every episode, loses its first frames too.

The list goes to the dataset's meta/dropped_anchors.json, the frames' index
in the dataset; scripts/lerobot_train_amp.py reads it from DROP_ANCHORS.

    uv run python src/data/hover_dwell.py ~/datasets/<name>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEEP_FRAMES = 5
"""Frames an anchor may lie before its descent, under the 10 actions an
evaluation runs between predictions."""
TOLERANCE_DEG = 1.5
"""How close every arm joint's state lies to the descent's start's."""
STILL_DEG = 1e-4
"""Most an arm joint's action changes between two frames it holds."""
OUTPUT = "dropped_anchors.json"


def descent_start(actions: np.ndarray, end: int) -> int:
    """The frame a descent starts from: the last one before the moving run
    of arm actions that ends before the held run ending at end, or -1 if
    the moving run goes back to the episode's start."""
    arm = actions[:, :-1]
    moved = np.abs(np.diff(arm, axis=0)).max(axis=1) >= STILL_DEG
    t = end
    while t > 0 and not moved[t - 1]:
        t -= 1
    if t == 0:
        return -1
    while t > 0 and moved[t - 1]:
        t -= 1
    return t


def descents(actions: np.ndarray) -> list[int]:
    """The frames the pick's and the place's descents start from, those
    the episode reaches."""
    gripper = actions[:, -1]
    closed = gripper.min()
    half = gripper[0] - 0.5 * (gripper[0] - closed)
    shut = np.flatnonzero(gripper < half)
    if not len(shut):
        return []
    starts = [descent_start(actions, int(shut[0]))]
    # The release opens the gripper again once it has closed all the way.
    gripped = int(np.argmin(gripper))
    opened = gripped + np.flatnonzero(
        gripper[gripped:] > closed + 0.5 * (half - closed)
    )
    if len(opened):
        starts.append(descent_start(actions, int(opened[0])))
    return [s for s in starts if s > 0]


def held_from(actions: np.ndarray, start: int) -> int:
    """The first frame of the run of held arm actions ending at start."""
    arm = actions[:, :-1]
    t = start
    while t > 0 and np.abs(arm[t] - arm[t - 1]).max() < STILL_DEG:
        t -= 1
    return t


def dwell_anchors(
    states: np.ndarray,
    actions: np.ndarray,
    keep: int = KEEP_FRAMES,
    tolerance: float = TOLERANCE_DEG,
    whole_hover: bool = False,
) -> np.ndarray:
    """An episode's frames, (frames,) indices, to leave out as anchors."""
    out = []
    previous = 0
    for start in descents(actions):
        near = np.abs(states[previous:start, :-1] - states[start, :-1]).max(axis=1)
        frames = previous + np.flatnonzero(near < tolerance)
        if whole_hover:
            held = np.arange(max(previous, held_from(actions, start)), start)
            frames = np.union1d(frames, held)
        out.append(frames[start - frames > keep])
        previous = start
    return np.concatenate(out) if out else np.zeros(0, dtype=int)


def write(
    root: Path,
    keep: int = KEEP_FRAMES,
    tolerance: float = TOLERANCE_DEG,
    whole_hover: bool = False,
) -> dict:
    """Write root's meta/dropped_anchors.json; returns counts."""
    data = pd.concat(
        pd.read_parquet(
            p,
            columns=[
                "index",
                "episode_index",
                "frame_index",
                "observation.state",
                "action",
            ],
        )
        for p in sorted((root / "data").rglob("*.parquet"))
    ).sort_values(["episode_index", "frame_index"])
    dropped = []
    descended = 0
    for _, episode in data.groupby("episode_index"):
        states = np.stack(episode["observation.state"].to_numpy())
        actions = np.stack(episode["action"].to_numpy())
        descended += len(descents(actions))
        dropped += (
            episode["index"]
            .to_numpy()[dwell_anchors(states, actions, keep, tolerance, whole_hover)]
            .tolist()
        )
    (root / "meta" / OUTPUT).write_text(json.dumps(sorted(int(i) for i in dropped)))
    return {
        "frames": len(data),
        "episodes": int(data["episode_index"].nunique()),
        "descents": descended,
        "dropped": len(dropped),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="List hover-dwell anchors to leave out."
    )
    parser.add_argument("root", type=Path, help="the dataset's directory")
    parser.add_argument("--keep", type=int, default=KEEP_FRAMES)
    parser.add_argument("--tolerance", type=float, default=TOLERANCE_DEG)
    parser.add_argument("--whole-hover", action="store_true")
    args = parser.parse_args()
    counts = write(args.root, args.keep, args.tolerance, args.whole_hover)
    print(
        f"{counts['dropped']} of {counts['frames']} anchors left out, "
        f"{counts['descents']} descents in {counts['episodes']} episodes"
    )


if __name__ == "__main__":
    main()
