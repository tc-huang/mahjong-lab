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

"""Ask whether pi0.5's vision encoder tells the mahjong faces apart in front_cam.

Reads the frames mahjong_lab.scripts.capture_faces wrote, has a pi0.5
checkpoint's vision encoder embed them as pi0.5 does (resized with padding to
224 x 224, in [-1, 1]), and samples its 16 x 16 grid of image tokens at each
tile's face center. A linear classifier then learns the 42 faces from those
tokens on 80 % of the frames and is scored on the rest: a face it cannot
tell apart from the frozen encoder's tokens is one pi0.5 has to learn to see,
or cannot see at 224 at all.

--finetune trains the encoder itself with that classifier, as pi0.5's
training does with freeze_vision_encoder=false: whether the encoder can learn
to tell the faces apart that it does not when frozen.

    uv run python scripts/analysis/face_probe.py outputs/faces/front_cam.npz \\
        --policy ~/pi05_base --out outputs/faces/probe.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lerobot.policies.common.vla_utils import resize_with_pad_torch
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

from mahjong_lab.faces import faces

SIZE = 224


def embed_at(model, frames: np.ndarray, pixels: np.ndarray, device) -> torch.Tensor:
    """The image tokens at each tile of a batch of frames, (frames, tiles,
    dim), bilinearly sampled from the token grid."""
    height, width = frames.shape[1:3]
    ratio = max(width / SIZE, height / SIZE)
    pad_top = (SIZE - int(height / ratio)) // 2
    pad_left = (SIZE - int(width / ratio)) // 2
    img = torch.from_numpy(frames).to(device).float() / 255
    img = resize_with_pad_torch(img, SIZE, SIZE)
    img = (img * 2.0 - 1.0).permute(0, 3, 1, 2)
    emb = model.embed_image(img)
    side = round(emb.shape[1] ** 0.5)
    grid = emb.transpose(1, 2).reshape(len(img), -1, side, side)
    px = torch.from_numpy(pixels).to(device)
    u = px[..., 0] / ratio + pad_left
    v = px[..., 1] / ratio + pad_top
    where = torch.stack([u / SIZE * 2 - 1, v / SIZE * 2 - 1], dim=-1)
    sampled = F.grid_sample(grid, where[:, :, None], align_corners=False)
    return sampled[..., 0].transpose(1, 2).float()


@torch.no_grad()
def tokens_at(policy, frames: np.ndarray, pixels: np.ndarray, batch: int) -> np.ndarray:
    """embed_at over all frames, (frames, tiles, dim)."""
    model = policy.model.paligemma_with_expert
    device = next(model.parameters()).device
    return np.concatenate(
        [
            embed_at(model, frames[i : i + batch], pixels[i : i + batch], device)
            .cpu()
            .numpy()
            for i in range(0, len(frames), batch)
        ]
    )


def finetune(
    policy,
    frames: np.ndarray,
    pixels: np.ndarray,
    labels: np.ndarray,
    is_test: np.ndarray,
    classes: int,
    device,
    batch: int,
    epochs: int,
) -> np.ndarray:
    """Train the vision encoder and projector with a linear classifier on
    each tile's token, on the frames not in is_test; predictions for the
    tiles of those in it, in frame order."""
    model = policy.model.paligemma_with_expert
    # embed_image uses only these; the rest of pi0.5 stays on the CPU.
    vision = model.paligemma.model.vision_tower.to(device)
    projector = model.paligemma.model.multi_modal_projector.to(device)
    dim = projector.linear.out_features
    head = torch.nn.Sequential(
        torch.nn.LayerNorm(dim), torch.nn.Linear(dim, classes)
    ).to(device)
    encoder = [*vision.parameters(), *projector.parameters()]
    for param in encoder:
        param.requires_grad = True
    opt = torch.optim.AdamW(
        [{"params": encoder, "lr": 1e-5}, {"params": head.parameters(), "lr": 1e-3}],
        weight_decay=1e-2,
    )
    train = np.flatnonzero(~is_test)
    steps = epochs * ((len(train) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, [1e-5, 1e-3], total_steps=steps, pct_start=0.1
    )
    rng = np.random.default_rng(1)
    for epoch in range(epochs):
        vision.train()
        losses = []
        for idx in np.array_split(rng.permutation(train), len(train) // batch):
            tokens = embed_at(model, frames[idx], pixels[idx], device)
            y = torch.from_numpy(labels[idx]).long().to(device)
            loss = F.cross_entropy(head(tokens).flatten(0, 1), y.flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        print(f"[finetune] epoch {epoch + 1} of {epochs}: loss {np.mean(losses):.4f}")
    vision.eval()
    test = np.flatnonzero(is_test)
    with torch.no_grad():
        return np.concatenate(
            [
                head(embed_at(model, frames[i], pixels[i], device))
                .argmax(-1)
                .flatten()
                .cpu()
                .numpy()
                for i in np.array_split(test, max(1, len(test) // batch))
            ]
        )


def fit(x_train, y_train, x_test, classes: int, device, epochs: int = 400):
    """A multinomial logistic regression with weight decay; test predictions."""
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    xt = torch.from_numpy((x_train - mean) / std).to(device)
    yt = torch.from_numpy(y_train).long().to(device)
    xs = torch.from_numpy((x_test - mean) / std).to(device)
    layer = torch.nn.Linear(xt.shape[1], classes).to(device)
    opt = torch.optim.AdamW(layer.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(layer(xt), yt).backward()
        opt.step()
    with torch.no_grad():
        return layer(xs).argmax(1).cpu().numpy()


def crops_at(
    frames: np.ndarray, pixels: np.ndarray, size: int, batch: int
) -> np.ndarray:
    """Each tile's size x size crop of the 224 x 224 input pi0.5 sees,
    (frames, tiles, 3, size, size) in [0, 1]."""
    height, width = frames.shape[1:3]
    ratio = max(width / SIZE, height / SIZE)
    pad_top = (SIZE - int(height / ratio)) // 2
    pad_left = (SIZE - int(width / ratio)) // 2
    half = size // 2
    out = []
    for start in range(0, len(frames), batch):
        img = torch.from_numpy(frames[start : start + batch]).float() / 255
        img = resize_with_pad_torch(img, SIZE, SIZE).permute(0, 3, 1, 2)
        img = F.pad(img, (half, half, half, half))
        px = pixels[start : start + batch]
        u = np.round(px[..., 0] / ratio + pad_left).astype(int) + half
        v = np.round(px[..., 1] / ratio + pad_top).astype(int) + half
        out.append(
            torch.stack(
                [
                    torch.stack(
                        [
                            img[f, :, vv - half : vv + half, uu - half : uu + half]
                            for uu, vv in zip(u[f], v[f])
                        ]
                    )
                    for f in range(len(img))
                ]
            ).numpy()
        )
    return np.concatenate(out)


def fit_cnn(x_train, y_train, x_test, classes: int, device, epochs: int = 60):
    """A small CNN on the crops, with random 90-degree turns and flips
    left out: tiles lie at any yaw, so the data already turns them."""
    net = torch.nn.Sequential(
        torch.nn.Conv2d(3, 64, 3, padding=1), torch.nn.ReLU(),
        torch.nn.Conv2d(64, 64, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
        torch.nn.Conv2d(64, 128, 3, padding=1), torch.nn.ReLU(),
        torch.nn.Conv2d(128, 128, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
        torch.nn.Conv2d(128, 256, 3, padding=1), torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Dropout(0.3),
        torch.nn.Linear(256, classes),
    ).to(device)  # fmt: skip
    xt = torch.from_numpy(x_train).to(device) * 2 - 1
    yt = torch.from_numpy(y_train).long().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 2e-3, total_steps=epochs * ((len(xt) + 255) // 256)
    )
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(xt), device=device).split(256):
            batch = xt[idx]
            # A shift of up to 2 px, as the projected center may be off.
            dx, dy = np.random.randint(-2, 3, 2)
            batch = torch.roll(batch, (int(dy), int(dx)), dims=(2, 3))
            opt.zero_grad()
            F.cross_entropy(net(batch), yt[idx]).backward()
            opt.step()
            sched.step()
    net.eval()
    with torch.no_grad():
        xs = torch.from_numpy(x_test).to(device) * 2 - 1
        return torch.cat([net(b).argmax(1) for b in xs.split(512)]).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("faces", type=Path, help="capture_faces.py's .npz")
    parser.add_argument("--policy", type=Path, default=None)
    parser.add_argument(
        "--cnn",
        action="store_true",
        help="train a small CNN on the tiles' 224-input crops instead: "
        "whether the faces can be told apart at pi0.5's resolution at all",
    )
    parser.add_argument(
        "--finetune",
        action="store_true",
        help="train the vision encoder with the linear classifier",
    )
    parser.add_argument("--epochs", type=int, default=10, help="--finetune's epochs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    data = np.load(args.faces)
    frames, labels, pixels = data["frames"], data["faces"], data["pixels"]
    depth = data["depth_m"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.policy is None and not args.cnn:
        parser.error("--policy is needed unless --cnn")

    rng = np.random.default_rng(0)
    order = rng.permutation(len(frames))
    test_frames = order[: max(1, len(frames) // 5)]
    is_test = np.zeros(len(frames), bool)
    is_test[test_frames] = True
    y = labels.reshape(-1)
    test = np.repeat(is_test, labels.shape[1])
    names = [f.id for f in faces()]
    if args.finetune:
        policy = PI05Policy.from_pretrained(args.policy)
        pred = finetune(
            policy, frames, pixels, labels, is_test, len(names), device,
            args.batch, args.epochs,
        )  # fmt: skip
    else:
        if args.cnn:
            feats = crops_at(frames, pixels, 32, args.batch)
        else:
            policy = PI05Policy.from_pretrained(args.policy).to(device).eval()
            feats = tokens_at(policy, frames, pixels, args.batch)
            del policy
        x = feats.reshape(-1, *feats.shape[2:])
        fitter = fit_cnn if args.cnn else fit
        pred = fitter(x[~test], y[~test], x[test], len(names), device)
    truth, far = y[test], depth.reshape(-1)[test]

    def accuracy(mask) -> dict:
        return {
            "n": int(mask.sum()),
            "accuracy": round(float((pred[mask] == truth[mask]).mean()), 3),
        }

    suits = defaultdict(list)
    for i, name in enumerate(names):
        suits[name.rsplit("_", 1)[0]].append(i)
    cut = np.quantile(far, [1 / 3, 2 / 3])
    report = {
        "tiles": {"train": int((~test).sum()), "test": int(test.sum())},
        "overall": accuracy(np.ones_like(truth, bool)),
        "by_suit": {
            s: accuracy(np.isin(truth, ids))
            for s, ids in suits.items()
            if np.isin(truth, ids).any()
        },
        "by_distance": {
            "near": accuracy(far < cut[0]),
            "middle": accuracy((far >= cut[0]) & (far < cut[1])),
            "far": accuracy(far >= cut[1]),
        },
        "by_face": {names[i]: accuracy(truth == i) for i in np.unique(truth)},
        "characters_confusion": [
            [int(((truth == a) & (pred == b)).sum()) for b in suits["characters"]]
            for a in suits["characters"]
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {k: report[k] for k in ("overall", "by_suit", "by_distance")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
