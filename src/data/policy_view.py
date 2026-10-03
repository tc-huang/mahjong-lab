"""Write camera frames as a VLA policy in LeRobot receives them.

pi0 and pi0.5 resize with LeRobot's resize_with_pad_torch and SmolVLA with
its resize_with_pad, both bilinear without antialiasing, to their configs'
default resolutions; this calls those same functions, so the frames match
what the policy sees, padding included. Use it to check by eye that the
tiles' faces still read before training on a camera layout.

Frames come from image files, or from an .npz written by
env.lightbox.newton.record_* (--key and --frames pick them). --crop cuts a
box out of each frame first, to try a crop before building it into a
dataset. Each output is written at the policy's resolution and, with
--zoom, enlarged by nearest neighbour for viewing.

    uv run python src/data/policy_view.py frame.png --out outputs/policy_view
"""

import argparse
import dataclasses
from pathlib import Path

import numpy as np
import torch
from lerobot.policies.common.vla_utils import resize_with_pad, resize_with_pad_torch
from lerobot.policies.pi0.configuration_pi0 import PI0Config
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from PIL import Image


def _default(config, field) -> tuple[int, int]:
    value = next(f.default for f in dataclasses.fields(config) if f.name == field)
    assert isinstance(value, tuple), value
    return value


# Per policy: the (height, width) its preprocessing resizes and pads to.
RESOLUTIONS = {
    "pi0": _default(PI0Config, "image_resolution"),
    "pi05": _default(PI05Config, "image_resolution"),
    # SmolVLA's config holds (width, height).
    "smolvla": _default(SmolVLAConfig, "resize_imgs_with_padding")[::-1],
}


def policy_input(rgb: np.ndarray, policy: str) -> np.ndarray:
    """An (H, W, 3) uint8 frame as the policy's preprocessing leaves it,
    back in uint8 for viewing; LeRobot then maps it to [-1, 1]."""
    height, width = RESOLUTIONS[policy]
    image = torch.from_numpy(rgb).float()[None] / 255.0
    if policy == "smolvla":
        out = resize_with_pad(image.permute(0, 3, 1, 2), height, width, pad_value=0)
        out = out.permute(0, 2, 3, 1)
    else:
        out = resize_with_pad_torch(image, height, width)
    return (out[0].numpy() * 255.0).round().clip(0, 255).astype(np.uint8)


def frames(args) -> list[tuple[str, np.ndarray]]:
    if args.npz is None:
        return [(p.stem, np.array(Image.open(p).convert("RGB"))) for p in args.images]
    episode = np.load(args.npz)
    images = episode[args.key]
    return [(f"{args.npz.stem}_{args.key}_f{i}", images[i]) for i in args.frames]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="*", type=Path)
    parser.add_argument("--npz", type=Path)
    parser.add_argument("--key", default="image_side_cam")
    parser.add_argument("--frames", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--policy", choices=list(RESOLUTIONS), nargs="+", default=["pi0", "smolvla"]
    )
    parser.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--zoom", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("outputs/policy_view"))
    args = parser.parse_args()
    if bool(args.images) == (args.npz is not None):
        parser.error("give image files or --npz, not both")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rgb in frames(args):
        if args.crop:
            # PIL pads a box past the frame's edge with black.
            rgb = np.array(Image.fromarray(rgb).crop(tuple(args.crop)))
            name += "_crop"
        for policy in args.policy:
            view = Image.fromarray(policy_input(rgb, policy))
            path = args.out / f"{name}_{policy}.png"
            view.save(path)
            if args.zoom > 1:
                size = (view.width * args.zoom, view.height * args.zoom)
                view.resize(size, Image.Resampling.NEAREST).save(
                    path.with_name(f"{path.stem}_x{args.zoom}.png")
                )
            print(path)


if __name__ == "__main__":
    main()
