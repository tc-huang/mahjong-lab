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

"""Show pi0.5 a camera as several crops, each its own 224 x 224 image, so a
tile spans more of the encoder's input: a policy preprocessor step, and the
edit that puts it into a checkpoint.

pi0.5 shrinks each image to 224 x 224 with bilinear interpolation and no
antialiasing (resize_with_pad_torch, openpi's), so the whole 640 x 480
front_cam gives a mahjong tile about 18 x 19 pixels, about one of SigLIP's
14-pixel patches. Offline, with a fine-tuned pi0.5's own vision encoder,
the token at each tile's face picked the target among the pad's seven
tiles in 63 % of 84 scenes, as the policy itself did, with the same
look-alike faces confused; front_cam as its two overlapping halves, each
shrunk with antialiasing, 90 %
(experiments/mahjong/v1_pi05_tray07_twos_detour_30k_zh_hant.md).

The step crops the source image to each region and resizes it to `size`
with antialiasing, writing it under the region's key: the source's own key
may be one, so the source is replaced. SPLITS are squares, one at each side of
the frame, so nothing is distorted or padded; STRETCHED_SPLITS, the halves the
90 % above was measured on and older checkpoints hold, are stretched. The
squares have not been compared offline. Each image in `padded` it shrinks
whole, as pi0.5's resize_with_pad_torch does, to fit `size` without
distortion and centered on black, but with antialiasing; untested offline,
as only front_cam was. On gripper_cam frames near a tile it mostly softens edges
(assets/media/mahjong_gripper_resize_compare.webp and
mahjong_gripper_resize_zoom.webp), so a new checkpoint leaves it off. An image already `size` passes pi0.5's own resize
untouched. Other images are left as they are.

    python -m models.split_camera <pretrained_model dir> [--stretch] [--fit-gripper]

edits a checkpoint in place: its policy preprocessor gains the step
(SPLITS, or STRETCHED_SPLITS with --stretch, and with --fit-gripper gripper_cam
in PADDED) right after its first, and its config the new image key, after the source's, so pi0.5
reads it. Rerunning it changes
nothing more. lerobot-eval and the training wrapper import this module, so
LeRobot finds the step by its registry name when it loads a checkpoint.

scripts/real/rollout_sim_lens.py imports this in its own PEP 723
environment, so keep its imports to what that header installs.
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.processor.pipeline import ObservationProcessorStep, ProcessorStepRegistry
from torchvision.transforms.v2 import functional as F

NAME = "split_camera_processor"
FRONT = "observation.images.front_cam"
SPLITS = {
    # (top, left, height, width) of the 640 x 480 frame: squares of its full
    # height at each side, overlapping by 320 px, so a tile is whole in at least
    # one.
    FRONT: [0, 0, 480, 480],
    f"{FRONT}_right": [0, 160, 480, 480],
}
STRETCHED_SPLITS = {
    # Rows 0 to 470; the halves overlap by 80 px.
    FRONT: [0, 0, 470, 360],
    f"{FRONT}_right": [0, 280, 470, 360],
}
SIZE = [224, 224]
PADDED = ["observation.images.gripper_cam"]


@ProcessorStepRegistry.register(NAME)
@dataclass
class SplitCameraProcessorStep(ObservationProcessorStep):
    source: str = FRONT
    regions: dict[str, list[int]] = field(default_factory=lambda: dict(SPLITS))
    """Each output image's key and its (top, left, height, width) in the
    source."""
    size: list[int] = field(default_factory=lambda: list(SIZE))
    padded: list[str] = field(default_factory=list)
    """Images shrunk whole to fit size, centered on black. Empty by default,
    so a checkpoint edited before the field existed reads as it did."""

    def observation(self, observation: dict) -> dict:
        if self.source not in observation:
            return observation
        image = observation[self.source]
        out = dict(observation)
        for key, (top, left, height, width) in self.regions.items():
            part = image[..., top : top + height, left : left + width]
            out[key] = F.resize(part, self.size, antialias=True).clamp(0.0, 1.0)
        for key in self.padded:
            if key in out:
                out[key] = fit(out[key], self.size)
        return out

    def get_config(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "regions": self.regions,
            "size": self.size,
            "padded": self.padded,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        observed = features[PipelineFeatureType.OBSERVATION]
        if self.source in observed:
            channels = observed[self.source].shape[0]
            for key in self.regions:
                observed[key] = PolicyFeature(
                    type=FeatureType.VISUAL, shape=(channels, *self.size)
                )
        for key in self.padded:
            if key in observed:
                observed[key] = PolicyFeature(
                    type=FeatureType.VISUAL,
                    shape=(observed[key].shape[0], *self.size),
                )
        return features


def fit(image: torch.Tensor, size: list[int]) -> torch.Tensor:
    """image (..., C, H, W) in [0, 1] shrunk to fit size and padded with 0
    around it, the sizes and padding resize_with_pad_torch's, with
    antialiasing."""
    height, width = image.shape[-2:]
    ratio = max(width / size[1], height / size[0])
    inner = [int(height / ratio), int(width / ratio)]
    small = F.resize(image, inner, antialias=True).clamp(0.0, 1.0)
    top, extra_h = divmod(size[0] - inner[0], 2)
    left, extra_w = divmod(size[1] - inner[1], 2)
    return torch.nn.functional.pad(
        small, (left, left + extra_w, top, top + extra_h), value=0.0
    )


def edit_checkpoint(
    path: Path, stretch: bool = False, fit_gripper: bool = False
) -> list[str]:
    """Put the step into the checkpoint at path, as the module's docstring
    says; returns its image keys, in the order pi0.5 reads them."""
    pre = path / "policy_preprocessor.json"
    pipeline = json.loads(pre.read_text())
    steps = [s for s in pipeline["steps"] if s["registry_name"] != NAME]
    config = {
        "source": FRONT,
        "regions": STRETCHED_SPLITS if stretch else SPLITS,
        "size": SIZE,
        "padded": PADDED if fit_gripper else [],
    }
    steps.insert(1, {"registry_name": NAME, "config": config})
    pipeline["steps"] = steps
    pre.write_text(json.dumps(pipeline, indent=2))

    cfg_path = path / "config.json"
    cfg = json.loads(cfg_path.read_text())
    features: dict = {}
    for key, value in cfg["input_features"].items():
        if key in SPLITS and key != FRONT:
            continue
        features[key] = value
        if key == FRONT:
            for new in SPLITS:
                if new != FRONT:
                    features[new] = {"type": "VISUAL", "shape": [3, *SIZE]}
    cfg["input_features"] = features
    cfg_path.write_text(json.dumps(cfg, indent=4))
    return [k for k, v in features.items() if v["type"] == "VISUAL"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add the step to a checkpoint.")
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--stretch",
        action="store_true",
        help="stretch the older halves, not crop squares",
    )
    parser.add_argument(
        "--fit-gripper", action="store_true", help="shrink gripper_cam here too"
    )
    args = parser.parse_args()
    print(edit_checkpoint(args.path, args.stretch, args.fit_gripper))
