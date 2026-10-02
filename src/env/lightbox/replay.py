"""Replay a recorded dataset's actions in env.lightbox.isaaclab.serve.

A check of the evaluation, not of a policy: each episode starts from the
layout it was recorded from and gets the dataset's own actions, at the
dataset's 30 fps, the way lerobot-eval's policies act through the server. If
the evaluation matches the recording, the episodes succeed again and the
joints follow the recorded states.

The episodes come from env.lightbox.isaaclab.record_dataset, which ran
scripted --seed first_seed + b for batch b with --num_envs per_seed, and
whose episodes the dataset holds in that order; so episode k is environment
k % per_seed of seed first_seed + k // per_seed, all of them having
succeeded. A batch added later, of another size, is replayed on its own:
--first-episode makes its first episode k = 0, e.g. --episodes 50-59
--first-episode 50 --first-seed 3 --per-seed 10. The server lays a seed's
out with reset(options={"layout_seed": seed}); it needs as many
environments as the highest one replayed, as an environment's layout
depends only on the draws before it.

For each episode it prints whether the server's success check passed and
when, against the recording's length; how far its first side_cam frame is
from the recording's (mean absolute difference, 0 to 255), which checks the
layout and is flagged past LAYOUT_MISMATCH; and how far the joints drift
from the recorded states while the actions last (degrees, the gripper on 0
to 100). Run it in the repository's uv environment, with the server
listening:

    PYTHONPATH=src uv run python -m env.lightbox.replay \\
        --root dataset/mahjong_isaac/l3a_tray_round --episodes 0-19
"""

import argparse
import json
from pathlib import Path

import numpy as np
from lerobot.datasets import LeRobotDataset

from data.sim_to_lerobot import from_lerobot_units, to_lerobot_units
from env.remote.client import RemoteVectorEnv

CAMERA = "side_cam"
# A first frame further than this from the recording's was likely laid out
# differently: recorded layouts replay within about 4, others are about 17.
LAYOUT_MISMATCH = 10.0


def mismatch(result: dict) -> bool:
    return result["first_frame_diff"] > LAYOUT_MISMATCH


def parse_episodes(spec: str, total: int) -> list[int]:
    """'0-19,25' to [0, ..., 19, 25]; 'all' to every episode."""
    if spec == "all":
        return list(range(total))
    episodes: list[int] = []
    for part in spec.split(","):
        first, _, last = part.partition("-")
        episodes.extend(range(int(first), int(last or first) + 1))
    return episodes


def episode_arrays(dataset: LeRobotDataset, episode: int) -> dict[str, np.ndarray]:
    """The episode's actions and states, and its first side_cam frame as
    (H, W, 3) uint8."""
    start = dataset.meta.episodes["dataset_from_index"][episode]
    end = dataset.meta.episodes["dataset_to_index"][episode]
    rows = dataset.hf_dataset.select(range(start, end)).with_format("numpy")
    frame = dataset[start][f"observation.images.{CAMERA}"].numpy()
    return {
        "action": np.stack(rows["action"]),
        "state": np.stack(rows["observation.state"]),
        "first_frame": np.round(frame.transpose(1, 2, 0) * 255).astype(np.uint8),
    }


def replay_seed(env, seed, episodes, arrays, gripper_range, max_steps):
    """Replay episodes, environment index to episode, laid out by seed."""
    obs, _ = env.reset(options={"layout_seed": seed})
    hold = obs["agent_pos"].copy()
    results = {}
    for e, episode in episodes.items():
        frame = obs["pixels"][CAMERA][e].astype(np.int16)
        recorded = arrays[episode]["first_frame"].astype(np.int16)
        results[episode] = {
            "seed": seed,
            "env": e,
            "frames": len(arrays[episode]["action"]),
            "first_frame_diff": float(np.abs(frame - recorded).mean()),
            "success": False,
            "success_step": None,
            "drift": [],
        }
    running = set(episodes)
    for t in range(max_steps):
        action = hold.copy()
        for e, episode in episodes.items():
            recorded = arrays[episode]["action"]
            action[e] = from_lerobot_units(
                recorded[min(t, len(recorded) - 1)], gripper_range
            )
        obs, _, terminated, truncated, _ = env.step(action)
        state = to_lerobot_units(obs["agent_pos"], gripper_range)
        for e in list(running):
            episode = episodes[e]
            result = results[episode]
            recorded = arrays[episode]["state"]
            # The observation after step t is the recording's frame t + 1,
            # unless the step ended the episode: Isaac Lab has then reset
            # the environment.
            if t + 1 < len(recorded) and not terminated[e]:
                result["drift"].append(np.abs(state[e] - recorded[t + 1]))
            if terminated[e]:
                result["success"], result["success_step"] = True, t + 1
            if terminated[e] or truncated[e]:
                running.discard(e)
        if not running:
            break
    for result in results.values():
        drift = np.array(result.pop("drift")) if result["drift"] else np.zeros((1, 6))
        result["drift_mean"] = drift.mean(axis=0).round(2).tolist()
        result["drift_max"] = drift.max(axis=0).round(2).tolist()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--episodes", default="all", help="e.g. 0-19,25 or all")
    parser.add_argument("--per-seed", type=int, default=20)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--first-episode", type=int, default=0)
    parser.add_argument("--url", default="ws://127.0.0.1:8765")
    parser.add_argument("--connect-timeout", type=float, default=1800.0)
    parser.add_argument("--out", type=Path, default=None, help="results as JSON")
    args = parser.parse_args()

    repo_id = args.repo_id or f"local/{args.root.name}"
    dataset = LeRobotDataset(repo_id, root=args.root)
    episodes = parse_episodes(args.episodes, dataset.meta.total_episodes)
    arrays = {episode: episode_arrays(dataset, episode) for episode in episodes}

    env = RemoteVectorEnv(args.url, connect_timeout=args.connect_timeout)
    try:
        by_seed: dict[int, dict[int, int]] = {}
        for episode in episodes:
            k = episode - args.first_episode
            if k < 0:
                raise SystemExit(f"episode {episode} is before --first-episode")
            seed = args.first_seed + k // args.per_seed
            by_seed.setdefault(seed, {})[k % args.per_seed] = episode
        # An environment's layout depends only on the draws before it, so
        # the server needs only as many as the highest one replayed.
        needed = 1 + max(e for group in by_seed.values() for e in group)
        if env.num_envs < needed:
            raise SystemExit(
                f"the server runs {env.num_envs} environments; "
                f"these episodes need {needed}"
            )
        gripper_range = np.array(env.description["joint_range"][5])
        max_steps = env.get_attr("_max_episode_steps")[0]
        results: dict[int, dict] = {}
        for seed, seed_episodes in sorted(by_seed.items()):
            results |= replay_seed(
                env, seed, seed_episodes, arrays, gripper_range, max_steps
            )
            for episode in sorted(seed_episodes.values()):
                r = results[episode]
                print(
                    f"episode {episode} (seed {seed}, env {r['env']}): "
                    f"success {r['success']} at step {r['success_step']} of "
                    f"{r['frames']} recorded; first frame off by "
                    f"{r['first_frame_diff']:.1f}"
                    f"{' (layout mismatch?)' if mismatch(r) else ''}"
                    f"; drift mean {r['drift_mean']}, "
                    f"max {r['drift_max']}",
                    flush=True,
                )
    finally:
        env.close()

    succeeded = sum(r["success"] for r in results.values())
    mismatched = sum(mismatch(r) for r in results.values())
    print(
        f"replayed {len(results)} episodes: {succeeded} succeeded, "
        f"{mismatched} with a first frame suggesting another layout"
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
