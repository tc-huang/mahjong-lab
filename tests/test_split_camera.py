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

import json

import pytest
import torch

pytest.importorskip("lerobot")

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.processor.pipeline import ProcessorStepRegistry
from torchvision.transforms.v2 import functional as F

from models.split_camera import (
    FRONT,
    NAME,
    PADDED,
    SIZE,
    SPLITS,
    STRETCHED_SPLITS,
    SplitCameraProcessorStep,
    edit_checkpoint,
)

GRIPPER = "observation.images.gripper_cam"
RIGHT = f"{FRONT}_right"


def frames(batch: int = 2) -> dict:
    torch.manual_seed(0)
    return {
        FRONT: torch.rand(batch, 3, 480, 640),
        GRIPPER: torch.rand(batch, 3, 480, 640),
        "observation.state": torch.zeros(batch, 6),
    }


def test_the_step_is_registered_by_name():
    assert ProcessorStepRegistry.get(NAME) is SplitCameraProcessorStep


def test_each_half_is_its_crop_shrunk_with_antialiasing():
    obs = frames()
    out = SplitCameraProcessorStep().observation(obs)
    for key, (top, left, height, width) in SPLITS.items():
        assert out[key].shape == (2, 3, *SIZE)
        crop = obs[FRONT][..., top : top + height, left : left + width]
        torch.testing.assert_close(out[key], F.resize(crop, SIZE, antialias=True))
    # The halves overlap: the right one starts left of where the left ends.
    assert SPLITS[RIGHT][1] < SPLITS[FRONT][1] + SPLITS[FRONT][3]
    assert out[GRIPPER] is obs[GRIPPER]


def test_a_padded_image_fits_as_pi05_resizes_it_but_antialiased():
    from lerobot.policies.common.vla_utils import resize_with_pad_torch

    obs = frames()
    out = SplitCameraProcessorStep(padded=[GRIPPER]).observation(obs)
    assert out[GRIPPER].shape == (2, 3, *SIZE)
    # pi0.5's own resize: 640 x 480 to 224 x 168, 28 rows of black above
    # and below; the same rows here, the picture between them antialiased.
    theirs = resize_with_pad_torch(obs[GRIPPER], *SIZE)
    assert torch.equal(theirs[..., :28, :] == 0, out[GRIPPER][..., :28, :] == 0)
    assert out[GRIPPER][..., :28, :].abs().max() == 0
    assert out[GRIPPER][..., 196:, :].abs().max() == 0
    torch.testing.assert_close(
        out[GRIPPER][..., 28:196, :],
        F.resize(obs[GRIPPER], [168, 224], antialias=True).clamp(0.0, 1.0),
    )
    # A 224 x 224 image skips pi0.5's resize.
    assert out[GRIPPER].shape[-2:] == tuple(SIZE)


def test_a_step_without_padded_leaves_the_gripper_camera():
    config = SplitCameraProcessorStep().get_config()
    config.pop("padded")
    obs = frames()
    assert SplitCameraProcessorStep(**config).observation(obs)[GRIPPER] is obs[GRIPPER]


def test_an_observation_without_the_camera_passes_untouched():
    obs = {GRIPPER: torch.rand(1, 3, 480, 640)}
    assert SplitCameraProcessorStep().observation(obs) is obs


def test_the_config_rebuilds_the_step():
    step = SplitCameraProcessorStep()
    again = SplitCameraProcessorStep(**json.loads(json.dumps(step.get_config())))
    obs = frames(1)
    torch.testing.assert_close(
        again.observation(obs)[RIGHT], step.observation(obs)[RIGHT]
    )


def test_the_features_gain_the_new_image():
    visual = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640))
    features = {PipelineFeatureType.OBSERVATION: {FRONT: visual, GRIPPER: visual}}
    out = SplitCameraProcessorStep().transform_features(features)
    observed = out[PipelineFeatureType.OBSERVATION]
    assert observed[RIGHT].shape == (3, *SIZE) and observed[FRONT].shape == (3, *SIZE)
    assert observed[GRIPPER].shape == (3, 480, 640)
    padded = SplitCameraProcessorStep(padded=[GRIPPER]).transform_features(
        {PipelineFeatureType.OBSERVATION: {FRONT: visual, GRIPPER: visual}}
    )
    assert padded[PipelineFeatureType.OBSERVATION][GRIPPER].shape == (3, *SIZE)


def checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "type": "pi05",
                "input_features": {
                    "observation.state": {"type": "STATE", "shape": [6]},
                    FRONT: {"type": "VISUAL", "shape": [3, 480, 640]},
                    GRIPPER: {"type": "VISUAL", "shape": [3, 480, 640]},
                },
            }
        )
    )
    (tmp_path / "policy_preprocessor.json").write_text(
        json.dumps(
            {
                "name": "policy_preprocessor",
                "steps": [
                    {"registry_name": "rename_observations_processor", "config": {}},
                    {"registry_name": "to_batch_processor", "config": {}},
                ],
            }
        )
    )
    return tmp_path


def test_editing_a_checkpoint_adds_the_step_and_the_image_once(tmp_path):
    path = checkpoint(tmp_path)
    keys = edit_checkpoint(path)
    assert keys == [FRONT, RIGHT, GRIPPER]
    first = (
        (path / "config.json").read_text(),
        (path / "policy_preprocessor.json").read_text(),
    )
    assert edit_checkpoint(path) == keys
    second = (
        (path / "config.json").read_text(),
        (path / "policy_preprocessor.json").read_text(),
    )
    assert first == second
    steps = json.loads(second[1])["steps"]
    assert [s["registry_name"] for s in steps] == [
        "rename_observations_processor",
        NAME,
        "to_batch_processor",
    ]
    assert json.loads(second[0])["input_features"][RIGHT]["shape"] == [3, *SIZE]
    assert steps[1]["config"]["padded"] == []


def test_the_squares_keep_the_proportions_and_reach_each_side():
    for top, left, height, width in SPLITS.values():
        assert height == width and top + height <= 480 and left + width <= 640
    lefts = [region[1] for region in SPLITS.values()]
    assert lefts[0] == 0 and lefts[1] + SPLITS[RIGHT][3] == 640


def test_an_edited_checkpoint_stretches_only_when_asked(tmp_path):
    (tmp_path / "policy_preprocessor.json").write_text(
        json.dumps({"steps": [{"registry_name": "rename"}]})
    )
    (tmp_path / "config.json").write_text(json.dumps({"input_features": {}}))

    def regions():
        steps = json.loads((tmp_path / "policy_preprocessor.json").read_text())["steps"]
        return steps[1]["config"]["regions"]

    edit_checkpoint(tmp_path)
    assert regions() == SPLITS
    edit_checkpoint(tmp_path, stretch=True)
    assert regions() == STRETCHED_SPLITS


def test_an_edited_checkpoint_fits_the_gripper_only_when_asked(tmp_path):
    (tmp_path / "policy_preprocessor.json").write_text(
        json.dumps({"steps": [{"registry_name": "rename"}]})
    )
    (tmp_path / "config.json").write_text(json.dumps({"input_features": {}}))
    edit_checkpoint(tmp_path, fit_gripper=True)
    steps = json.loads((tmp_path / "policy_preprocessor.json").read_text())["steps"]
    assert steps[1]["config"]["padded"] == PADDED == [GRIPPER]
