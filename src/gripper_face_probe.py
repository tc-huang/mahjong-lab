"""Ask whether a robomimic policy's gripper_cam encoder tells the target face apart.

The reach demonstrations end holding the gripper still over the target, so
the last frame of each episode shows the target's face below gripper_cam,
and the episode's instruction names it. The checkpoint's gripper_cam encoder
embeds those frames, FiLM-conditioned on one fixed instruction for all of
them, so the instruction cannot carry the label, and a linear classifier
learns the faces on 80 % of the episodes and is scored on the rest. The same
encoder freshly initialized is the control: what the policy's training added
to telling the faces apart.

Two features per frame: the ResNet's last feature map averaged over space
(512), and the 64 the camera hands the LSTM (keypoints, projected).

    uv run python src/gripper_face_probe.py <pretrained_model> \\
        --repo_id tc-huang/mahjong_v1_reach07_v0_1k
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.import_utils import register_third_party_plugins

CAMERA = "gripper_cam"
KEY = f"observation.images.{CAMERA}"
LANGUAGE = "observation.language.embedding"


@torch.no_grad()
def features(policy, images: torch.Tensor, language: torch.Tensor) -> dict:
    """The pooled ResNet features and the camera's output for (B, 3, H, W)."""
    camera = policy.encoder.cameras[CAMERA]
    encoder = camera.encoder
    x = camera.crop(camera.resize(images))
    maps = encoder.backbone[:4](x)
    for block, film in zip(encoder.residual_blocks(), encoder.film, strict=True):
        maps = film(block(maps), language)
    return {
        "resnet_pooled": maps.mean(dim=(2, 3)).cpu().numpy(),
        "camera_output": camera(images, language).cpu().numpy(),
    }


def fit(x_train, y_train, x_test, classes: int, epochs: int = 400) -> np.ndarray:
    """A multinomial logistic regression with weight decay; test predictions."""
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    xt = torch.from_numpy((x_train - mean) / std).float()
    yt = torch.from_numpy(y_train).long()
    xs = torch.from_numpy((x_test - mean) / std).float()
    layer = torch.nn.Linear(xt.shape[1], classes)
    opt = torch.optim.AdamW(layer.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(layer(xt), yt).backward()
        opt.step()
    with torch.no_grad():
        return layer(xs).argmax(1).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe a gripper_cam encoder.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--repo_id", required=True)
    parser.add_argument("--from_end", type=int, default=1, help="frame from the end")
    parser.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    register_third_party_plugins()
    config = PreTrainedConfig.from_pretrained(args.checkpoint)
    config.device = args.device
    policy_cls = get_policy_class(config.type)
    trained = policy_cls.from_pretrained(args.checkpoint, config=config)
    torch.manual_seed(0)
    fresh = policy_cls(config)
    policies = {
        "trained": trained.to(args.device).eval(),
        "fresh": fresh.to(args.device).eval(),
    }
    pre, _ = make_pre_post_processors(
        config,
        pretrained_path=str(args.checkpoint),
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )

    dataset = LeRobotDataset(args.repo_id)
    ends = dataset.meta.episodes["dataset_to_index"]
    indices = [int(end) - args.from_end for end in ends]
    tasks = sorted(set(dataset.meta.tasks.index))
    fixed = tasks[0]

    images, labels = [], []
    for index in indices:
        frame = dataset[index]
        images.append(frame[KEY])
        labels.append(tasks.index(frame["task"]))
    labels_np = np.array(labels)

    feats: dict[str, dict[str, list]] = {name: {} for name in policies}
    for start in range(0, len(images), args.batch):
        batch = torch.stack(images[start : start + args.batch])
        state = torch.zeros(
            len(batch), config.input_features["observation.state"].shape[0]
        )
        obs = pre(
            {KEY: batch, "observation.state": state, "task": [fixed] * len(batch)}
            | {
                key: torch.zeros(len(batch), *feature.shape)
                for key, feature in config.image_features.items()
                if key != KEY
            }
        )
        for name, policy in policies.items():
            for kind, value in features(policy, obs[KEY], obs[LANGUAGE]).items():
                feats[name].setdefault(kind, []).append(value)

    rng = np.random.default_rng(0)
    order = rng.permutation(len(labels_np))
    test = np.zeros(len(labels_np), bool)
    test[order[: len(order) // 5]] = True
    report = {
        "episodes": {"train": int((~test).sum()), "test": int(test.sum())},
        "frame_from_end": args.from_end,
        "fixed_instruction": fixed,
        "chance": round(1 / len(tasks), 3),
        "label_counts": dict(Counter(tasks[i] for i in labels_np)),
    }
    for name in policies:
        for kind, chunks in feats[name].items():
            x = np.concatenate(chunks)
            pred = fit(x[~test], labels_np[~test], x[test], len(tasks))
            truth = labels_np[test]
            per_task = {
                tasks[t]: round(float((pred[truth == t] == t).mean()), 3)
                for t in range(len(tasks))
            }
            report[f"{name}/{kind}"] = {
                "accuracy": round(float((pred == truth).mean()), 3),
                "per_instruction": per_task,
            }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
