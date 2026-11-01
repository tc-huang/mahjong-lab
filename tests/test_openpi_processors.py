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

import torch
from lerobot.lerobot_types import TransitionKey
from lerobot.processor import DataProcessorPipeline

from models.openpi_processors import (
    OpenpiAugmentProcessorStep,
    OpenpiPromptProcessorStep,
    _adjust_brightness,
    _adjust_contrast,
    _hsv_to_rgb,
    _rgb_to_hsv,
)

FRONT = "observation.images.image"
WRIST = "observation.images.wrist_image"


def _transition(images, action=True):
    return {
        TransitionKey.OBSERVATION: dict(images),
        TransitionKey.ACTION: torch.zeros(len(next(iter(images.values()))), 7)
        if action
        else None,
        TransitionKey.COMPLEMENTARY_DATA: {},
    }


def _images(batch=2, size=32):
    torch.manual_seed(0)
    return {
        FRONT: torch.rand(batch, 3, size, size),
        WRIST: torch.rand(batch, 3, size, size),
    }


def test_prompt_matches_openpi_without_state():
    step = OpenpiPromptProcessorStep()
    out = step({TransitionKey.COMPLEMENTARY_DATA: {"task": [" Pick the 6_sou\ntile "]}})
    assert out[TransitionKey.COMPLEMENTARY_DATA]["task"] == ["Pick the 6 sou tile\n"]


def test_augment_leaves_inference_batches_alone():
    images = _images()
    out = OpenpiAugmentProcessorStep(geometric_keys=[FRONT], probability=1.0)(
        _transition(images, action=False)
    )
    for key, image in images.items():
        assert torch.equal(out[TransitionKey.OBSERVATION][key], image)


def test_augment_crops_only_geometric_keys():
    images = _images()
    out = OpenpiAugmentProcessorStep(geometric_keys=[FRONT], probability=0.0)(
        _transition(images)
    )[TransitionKey.OBSERVATION]
    assert not torch.equal(out[FRONT], images[FRONT])
    assert torch.equal(out[WRIST], images[WRIST])


def test_identity_geometry_keeps_the_image():
    images = _images()
    step = OpenpiAugmentProcessorStep(
        geometric_keys=[FRONT], crop_scale=1.0, max_degrees=0.0, probability=0.0
    )
    out = step(_transition(images))[TransitionKey.OBSERVATION]
    torch.testing.assert_close(out[FRONT], images[FRONT])


def test_hsv_round_trip():
    image = _images()[FRONT][0]
    torch.testing.assert_close(_hsv_to_rgb(*_rgb_to_hsv(image)), image)


def test_color_matches_augmax_formulas():
    value = torch.tensor([0.0, 0.5, 1.0])
    torch.testing.assert_close(
        _adjust_brightness(value, 0.3), torch.tensor([0.3, 0.65, 1.0])
    )
    torch.testing.assert_close(
        _adjust_brightness(value, -0.3), torch.tensor([0.0, 0.35, 0.7])
    )
    # The contrast map fixes 0, 0.5 and 1 and stays inside [0, 1].
    for amount in (-0.4, 0.4):
        out = _adjust_contrast(torch.linspace(0, 1, 101), amount)
        torch.testing.assert_close(out[[0, 50, 100]], torch.tensor([0.0, 0.5, 1.0]))
        assert out.min() >= 0 and out.max() <= 1


def test_augmented_colors_stay_in_range():
    images = _images(batch=8)
    out = OpenpiAugmentProcessorStep(geometric_keys=[FRONT], probability=1.0)(
        _transition(images)
    )[TransitionKey.OBSERVATION]
    for image in out.values():
        assert image.min() >= -1e-6 and image.max() <= 1 + 1e-6


def test_pipeline_saves_and_loads_by_class_path(tmp_path):
    steps = [
        OpenpiPromptProcessorStep(),
        OpenpiAugmentProcessorStep(geometric_keys=[FRONT], hue=0.05),
    ]
    DataProcessorPipeline(steps=steps, name="pre").save_pretrained(tmp_path)
    loaded = DataProcessorPipeline.from_pretrained(tmp_path, config_filename="pre.json")
    assert [type(s) for s in loaded.steps] == [type(s) for s in steps]
    assert loaded.steps[1].get_config() == steps[1].get_config()
