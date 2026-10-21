"""Ask whether a robomimic policy's front_cam features locate the instructed tile.

A spatial softmax camera hands the policy keypoint positions, not what a
tile is, so the question for it is whether its keypoints, FiLM-conditioned
on the instruction, move to where the named tile lies. Each demonstration
ends holding the tip over the target, so its last shoulder_pan says where
the target was, its bearing from the base; its first front_cam frame shows every tile with the arm at
rest. Ridge and k-nearest-neighbour regressions learn that angle from the first
frame's spatial softmax keypoints on 80 % of the episodes, the instruction its own,
and is scored on the rest three ways: with the episode's own instruction,
with another of the instructions, and by the training mean. Features that
locate the instructed tile score far better with the own instruction than
with another; features that ignore it score the same.

    uv run python src/target_probe.py <pretrained_model> \\
        --repo_id tc-huang/mahjong_v1_reach07_v0_1k
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.import_utils import register_third_party_plugins

CAMERA = "front_cam"
KEY = f"observation.images.{CAMERA}"
LANGUAGE = "observation.language.embedding"
STATE = "observation.state"


def ridge(x_train, y_train, alpha: float = 1.0):
    """Returns a function predicting y from x, fit with an L2 penalty."""
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    xs = (x_train - mean) / std
    xs = np.hstack([xs, np.ones((len(xs), 1))])
    eye = np.eye(xs.shape[1])
    eye[-1, -1] = 0
    w = np.linalg.solve(xs.T @ xs + alpha * eye, xs.T @ y_train)
    return lambda x: np.hstack([(x - mean) / std, np.ones((len(x), 1))]) @ w


def knn(x_train, y_train, k: int = 10):
    """Returns a function predicting y as the mean of the k nearest training x."""
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    xs = (x_train - mean) / std

    def predict(x):
        d = (((x - mean) / std)[:, None, :] - xs[None]) ** 2
        nearest = np.argsort(d.sum(-1), axis=1)[:, :k]
        return y_train[nearest].mean(1)

    return predict


@torch.no_grad()
def camera_features(policy, pre, images, tasks, state_dim, other_images) -> np.ndarray:
    obs = pre(
        {KEY: images, STATE: torch.zeros(len(images), state_dim), "task": tasks}
        | other_images
    )
    camera = policy.encoder.cameras[CAMERA]
    encoder = camera.encoder
    maps = encoder.backbone[:4](camera.crop(camera.resize(obs[KEY])))
    for block, film in zip(encoder.residual_blocks(), encoder.film, strict=True):
        maps = film(block(maps), obs[LANGUAGE])
    # The spatial softmax's keypoint coordinates, before the projection.
    return encoder.pool(maps).flatten(start_dim=1).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe instructed localization.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--repo_id", required=True)
    parser.add_argument(
        "--frame",
        type=int,
        default=1,
        help="frame from the start; negative from the end",
    )
    parser.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    register_third_party_plugins()
    config = PreTrainedConfig.from_pretrained(args.checkpoint)
    config.device = args.device
    policy_cls = get_policy_class(config.type)
    torch.manual_seed(0)
    policies = {
        "trained": policy_cls.from_pretrained(args.checkpoint, config=config),
        "fresh": policy_cls(config),
    }
    for policy in policies.values():
        policy.to(args.device).eval()
    pre, _ = make_pre_post_processors(
        config,
        pretrained_path=str(args.checkpoint),
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )
    state_dim = config.input_features[STATE].shape[0]

    dataset = LeRobotDataset(args.repo_id)
    starts = dataset.meta.episodes["dataset_from_index"]
    ends = dataset.meta.episodes["dataset_to_index"]
    names = sorted(set(dataset.meta.tasks.index))
    rng = np.random.default_rng(0)
    images, own, other, targets = [], [], [], []
    for start, end in zip(starts, ends, strict=True):
        index = int(start) + args.frame if args.frame >= 0 else int(end) + args.frame
        frame = dataset[index]
        images.append(frame[KEY])
        own.append(frame["task"])
        other.append(rng.choice([n for n in names if n != frame["task"]]))
        # shoulder_pan where the demonstration held still: the target's
        # bearing from the base. The other joints also depend on the
        # configuration the scripted IK happened to pick from a random start.
        targets.append(dataset[int(end) - 1][STATE].numpy()[:1])
    y = np.stack(targets)

    feats: dict[str, dict[str, list]] = {n: {"own": [], "other": []} for n in policies}
    for i in range(0, len(images), args.batch):
        batch = torch.stack(images[i : i + args.batch])
        rest = {
            key: torch.zeros(len(batch), *feature.shape)
            for key, feature in config.image_features.items()
            if key != KEY
        }
        for name, policy in policies.items():
            for which, tasks in (("own", own), ("other", other)):
                feats[name][which].append(
                    camera_features(
                        policy, pre, batch, tasks[i : i + args.batch], state_dim, rest
                    )
                )

    order = rng.permutation(len(y))
    test = np.zeros(len(y), bool)
    test[order[: len(order) // 5]] = True
    spread = float(np.abs(y[test] - y[~test].mean(0)).mean())
    report: dict = {
        "episodes": {"train": int((~test).sum()), "test": int(test.sum())},
        "frame": args.frame,
        "error_deg_by_training_mean": round(spread, 2),
    }
    for name in policies:
        x_own = np.concatenate(feats[name]["own"])
        x_other = np.concatenate(feats[name]["other"])
        report[name] = {}
        for fit_name, fit in (("ridge", ridge), ("knn", knn)):
            predict = fit(x_own[~test], y[~test])
            report[name][fit_name] = {
                "error_deg_own_instruction": round(
                    float(np.abs(predict(x_own[test]) - y[test]).mean()), 2
                ),
                "error_deg_other_instruction": round(
                    float(np.abs(predict(x_other[test]) - y[test]).mean()), 2
                ),
            }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
