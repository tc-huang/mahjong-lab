"""Probe whether a policy holds still where its demonstrations do, open loop.

When it was written, the reach tasks succeeded only once every joint turned
at most 0.046 rad/s, one encoder count per control step, for 30 steps
running; they have since dropped the speed (src/env/mahjong/tasks/README.md),
and the hold threshold here is still that one. This
feeds a checkpoint each frame of some of a dataset's episodes in order, as
lerobot-eval does, resetting it per episode, and compares its actions with
the recorded ones:

- the error over each episode, per joint;
- over each episode's last 30 frames, where the scripted demonstrations hold
  still, how far the predicted action moves from one step to the next, as a
  speed, and the share of those steps within the hold threshold;
- the same step-to-step speed at the steps where a recurrent policy resets
  its state (every rnn_horizon steps), against the others.

The frames are the recorded ones, so the policy never drifts: a policy that
cannot keep its action still here cannot hold still in closed loop either,
whatever the task's success terms.

    uv run python -m analysis.hold_probe <pretrained_model> \\
        --repo_id tc-huang/mahjong_v1_reach07_v0_1k --episodes 21
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.import_utils import register_third_party_plugins

FPS = 30
HOLD_STEPS = 30
HOLD_RAD_S = 2 * math.pi / 4096 * FPS
"""The tasks' stillness threshold: one encoder count per control step."""


def run_episode(policy, pre, post, dataset: LeRobotDataset, episode: int) -> dict:
    start = int(dataset.meta.episodes["dataset_from_index"][episode])
    end = int(dataset.meta.episodes["dataset_to_index"][episode])
    policy.reset()
    predicted, recorded = [], []
    for index in range(start, end):
        frame = dataset[index]
        batch = {
            key: value.unsqueeze(0) if torch.is_tensor(value) else value
            for key, value in frame.items()
            if key.startswith("observation.")
        }
        batch["task"] = [frame["task"]]
        with torch.no_grad():
            action = post(policy.select_action(pre(batch)))
        predicted.append(action.squeeze(0).float().cpu().numpy())
        recorded.append(frame["action"].numpy())
    return {"predicted": np.stack(predicted), "recorded": np.stack(recorded)}


def step_speed(actions: np.ndarray) -> np.ndarray:
    """(steps - 1,) the fastest arm joint's commanded speed between steps, in
    rad/s; the arm's joints are in degrees, the gripper (last) left out."""
    return np.abs(np.diff(actions[:, :-1], axis=0)).max(axis=1) * math.pi / 180 * FPS


def summarize(runs: list[dict], horizon: int | None) -> dict:
    errors = np.concatenate([np.abs(r["predicted"] - r["recorded"]) for r in runs])
    hold_pred = np.concatenate([step_speed(r["predicted"][-HOLD_STEPS:]) for r in runs])
    hold_rec = np.concatenate([step_speed(r["recorded"][-HOLD_STEPS:]) for r in runs])
    result = {
        "episodes": len(runs),
        "error_deg_per_joint": errors.mean(axis=0).round(3).tolist(),
        "hold_threshold_rad_s": round(HOLD_RAD_S, 4),
        "hold_speed_rad_s_median": {
            "predicted": round(float(np.median(hold_pred)), 4),
            "recorded": round(float(np.median(hold_rec)), 4),
        },
        "hold_steps_within_threshold": {
            "predicted": round(float((hold_pred <= HOLD_RAD_S).mean()), 3),
            "recorded": round(float((hold_rec <= HOLD_RAD_S).mean()), 3),
        },
    }
    if horizon:
        speeds = [step_speed(r["predicted"]) for r in runs]
        # Step i of step_speed() goes from action i to i + 1; the state resets
        # before actions horizon, 2 * horizon, ...
        at_reset = np.concatenate([s[horizon - 1 :: horizon] for s in speeds])
        mask = [np.ones(len(s), bool) for s in speeds]
        for m in mask:
            m[horizon - 1 :: horizon] = False
        others = np.concatenate([s[m] for s, m in zip(speeds, mask, strict=True)])
        result["speed_rad_s_median"] = {
            "at_state_reset": round(float(np.median(at_reset)), 4),
            "other_steps": round(float(np.median(others)), 4),
        }
        # The hold window's steps are the last HOLD_STEPS - 1 of each episode's.
        window = HOLD_STEPS - 1
        hold_other, hold_at_reset, still = [], [], []
        for s, m in zip(speeds, mask, strict=True):
            s_hold, m_hold = s[-window:], m[-window:]
            hold_other.append(s_hold[m_hold])
            hold_at_reset.append(s_hold[~m_hold])
            still.append(bool((s_hold[m_hold] <= HOLD_RAD_S).all()))
        hold_reset = np.concatenate(hold_at_reset)
        result["hold_steps_within_threshold_split"] = {
            "at_state_reset": round(float((hold_reset <= HOLD_RAD_S).mean()), 3),
            "other_steps": round(
                float((np.concatenate(hold_other) <= HOLD_RAD_S).mean()), 3
            ),
        }
        result["hold_windows_still_but_for_resets"] = round(float(np.mean(still)), 3)
        result["hold_windows_still"] = round(
            float(np.mean([(s[-window:] <= HOLD_RAD_S).all() for s in speeds])), 3
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Probe whether a policy holds still, open loop."
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--repo_id", required=True)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=21)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    register_third_party_plugins()
    config = PreTrainedConfig.from_pretrained(args.checkpoint)
    config.device = args.device
    policy = get_policy_class(config.type).from_pretrained(
        args.checkpoint, config=config
    )
    policy = policy.to(args.device).eval()
    pre, post = make_pre_post_processors(
        config,
        pretrained_path=str(args.checkpoint),
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )
    dataset = LeRobotDataset(args.repo_id, root=args.root)
    # Spread the episodes over the dataset, which records them in seed order.
    episodes = np.linspace(0, dataset.meta.total_episodes - 1, args.episodes).astype(
        int
    )
    torch.manual_seed(0)
    runs = [run_episode(policy, pre, post, dataset, int(e)) for e in episodes]
    print(json.dumps(summarize(runs, getattr(config, "rnn_horizon", None)), indent=2))


if __name__ == "__main__":
    main()
