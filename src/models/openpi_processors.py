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

"""LeRobot processor steps that reproduce what openpi does around pi0.5.

They let LeRobot's PI05 policy train as an openpi config does, such as
VLABench's pi05_ft_vlabench_primitive in the authors' openpi fork
(Shiduo-zh/openpi, branch pi05):

- OpenpiPromptProcessorStep formats the prompt without the state, as openpi's
  PaligemmaTokenizer does with discrete_state_input=False. LeRobot's
  Pi05PrepareStateTokenizerProcessorStep always writes the discretized state
  into the prompt.
- OpenpiAugmentProcessorStep applies the training-time image augmentation of
  openpi's preprocess_observation, with augmax 0.4.1's semantics.

Neither is registered: a pipeline saves them by class path, so loading a
checkpoint that uses them needs src/ on the import path (PYTHONPATH=src).
"""

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import EnvTransition, TransitionKey
from lerobot.processor import ProcessorStep


@dataclass
class OpenpiPromptProcessorStep(ProcessorStep):
    """Cleans the task text as openpi does and ends it with a newline.

    openpi tokenizes encode(text, add_bos=True) + encode("\\n"); LeRobot's
    TokenizerProcessorStep on text + "\\n" gives the same token ids.
    """

    task_key: str = "task"

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()
        data = dict(transition.get(TransitionKey.COMPLEMENTARY_DATA) or {})
        tasks = data.get(self.task_key)
        if tasks is None:
            raise ValueError("No task found in complementary data")
        if isinstance(tasks, str):
            tasks = [tasks]
        data[self.task_key] = [
            task.strip().replace("_", " ").replace("\n", " ") + "\n" for task in tasks
        ]
        transition[TransitionKey.COMPLEMENTARY_DATA] = data
        return transition

    def get_config(self) -> dict[str, Any]:
        return {"task_key": self.task_key}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


def _rgb_to_hsv(image: torch.Tensor) -> tuple[torch.Tensor, ...]:
    value, argmax = image.max(dim=0)
    spread = value - image.min(dim=0).values
    second = image.gather(0, ((argmax + 1) % 3)[None])[0]
    third = image.gather(0, ((argmax + 2) % 3)[None])[0]
    hue = torch.where(
        spread == 0, 0.0, (2 * argmax + (second - third) / spread.clamp_min(1e-12)) / 6
    )
    saturation = torch.where(value == 0, 0.0, spread / value.clamp_min(1e-12))
    return hue, saturation, value


def _hsv_to_rgb(
    hue: torch.Tensor, saturation: torch.Tensor, value: torch.Tensor
) -> torch.Tensor:
    n = torch.tensor([5.0, 3.0, 1.0], device=hue.device)[:, None, None]
    k = torch.remainder(n + hue * 6, 6)
    ramp = torch.clamp(torch.minimum(k, 4 - k), 0, 1)
    return value - value * saturation * ramp


def _adjust_brightness(value: torch.Tensor, amount: float) -> torch.Tensor:
    if amount < 0:
        return value * (1 + amount)
    return value * (1 - amount) + amount


def _adjust_contrast(value: torch.Tensor, amount: float) -> torch.Tensor:
    slant = math.tan((amount + 1) * math.pi / 4)
    if abs(slant - 1) < 1e-12:
        return value
    p1 = (slant - slant**2) / (2 * (1 - slant**2))
    p2 = 1 - p1
    middle = slant * (value - 0.5) + 0.5
    low = value / slant
    high = value / slant + 1 - 1 / slant
    return torch.where(value < p1, low, torch.where(value > p2, high, middle))


@dataclass
class OpenpiAugmentProcessorStep(ProcessorStep):
    """openpi's training-time image augmentation, on batches that carry actions.

    For each image independently: the cameras in geometric_keys get a random
    95% crop resized back, then a rotation of -5 to 5 degrees (bilinear,
    zeros outside); every camera then gets augmax's ColorJitter(brightness=0.3,
    contrast=0.4, saturation=0.5) as openpi calls it, so with augmax's
    defaults p=0.5 and hue=0.1. augmax 0.4.1 computes the saturation change
    and discards it, so saturation stays as it is here too. openpi crops and
    rotates the cameras whose key lacks "wrist"; for VLABench that is only the
    front camera, since second_image fills its left_wrist_0_rgb slot.

    Inference batches carry no action and pass through unchanged. openpi
    augments after resizing to 224 x 224; this augments at the dataset's
    resolution before PI05 resizes, which the crop, rotation and per-pixel
    color changes do not depend on beyond resampling.
    """

    geometric_keys: list[str] = field(default_factory=list)
    image_prefix: str = "observation.images."
    crop_scale: float = 0.95
    max_degrees: float = 5.0
    brightness: float = 0.3
    contrast: float = 0.4
    hue: float = 0.1
    probability: float = 0.5

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        if transition.get(TransitionKey.ACTION) is None:
            return transition
        transition = transition.copy()
        observation = dict(transition.get(TransitionKey.OBSERVATION) or {})
        for key, images in observation.items():
            if not key.startswith(self.image_prefix):
                continue
            images = images.clone()
            for i in range(images.shape[0]):
                image = images[i]
                if key in self.geometric_keys:
                    image = self._geometric(image)
                images[i] = self._color(image)
            observation[key] = images
        transition[TransitionKey.OBSERVATION] = observation
        return transition

    def _uniform(self, low: float, high: float) -> float:
        return low + (high - low) * torch.rand(()).item()

    def _geometric(self, image: torch.Tensor) -> torch.Tensor:
        _, height, width = image.shape
        # Normalized [-1, 1] coordinates: a crop of scale s may shift its
        # center by up to 1 - s.
        limit = 1 - self.crop_scale
        shift_y = self._uniform(-limit, limit)
        shift_x = self._uniform(-limit, limit)
        theta = math.radians(self._uniform(-self.max_degrees, self.max_degrees))
        cos, sin = math.cos(theta), math.sin(theta)
        aspect = height / width
        s = self.crop_scale
        # Rotation in pixel space, expressed in normalized coordinates.
        matrix = torch.tensor(
            [
                [s * cos, s * sin * aspect, shift_x],
                [-s * sin / aspect, s * cos, shift_y],
            ],
            dtype=image.dtype,
            device=image.device,
        )
        grid = F.affine_grid(matrix[None], [1, *image.shape], align_corners=False)
        return F.grid_sample(
            image[None],
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )[0]

    def _color(self, image: torch.Tensor) -> torch.Tensor:
        if torch.rand(()).item() >= self.probability:
            return image
        hue, saturation, value = _rgb_to_hsv(image)
        value = _adjust_brightness(
            value, self._uniform(-self.brightness, self.brightness)
        )
        value = _adjust_contrast(value, self._uniform(-self.contrast, self.contrast))
        hue = hue + self._uniform(-self.hue, self.hue)
        return _hsv_to_rgb(hue, saturation, value)

    def get_config(self) -> dict[str, Any]:
        return {
            "geometric_keys": list(self.geometric_keys),
            "image_prefix": self.image_prefix,
            "crop_scale": self.crop_scale,
            "max_degrees": self.max_degrees,
            "brightness": self.brightness,
            "contrast": self.contrast,
            "hue": self.hue,
            "probability": self.probability,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features
