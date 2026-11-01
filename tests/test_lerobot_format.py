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

import math

import numpy as np

from data.lerobot_format import (
    from_lerobot_units,
    joint_feature_names,
    lerobot_features,
    to_lerobot_units,
)

GRIPPER_RANGE = np.array([-0.174533, 1.7453292])


def test_arm_joints_in_degrees() -> None:
    q = np.array([0.0, math.pi / 2, -math.pi / 4, 0.1, -0.2, 0.0])
    out = to_lerobot_units(q, GRIPPER_RANGE)
    np.testing.assert_allclose(out[:5], np.degrees(q[:5]), rtol=1e-6)


def test_gripper_spans_0_to_100_over_its_range() -> None:
    q = np.zeros((4, 6))
    q[:, 5] = [GRIPPER_RANGE[0], GRIPPER_RANGE.mean(), GRIPPER_RANGE[1], 3.0]
    out = to_lerobot_units(q, GRIPPER_RANGE)
    np.testing.assert_allclose(out[:, 5], [0.0, 50.0, 100.0, 100.0], atol=1e-4)


def test_from_lerobot_units_undoes_to_lerobot_units() -> None:
    q = np.array([[0.1, -0.5, 1.2, -1.5, 0.3, 0.8]], np.float32)
    values = to_lerobot_units(q, GRIPPER_RANGE)
    np.testing.assert_allclose(from_lerobot_units(values, GRIPPER_RANGE), q, atol=1e-6)


def test_from_lerobot_units_clips_the_gripper_to_its_range() -> None:
    over = np.array([[0, 0, 0, 0, 0, 150.0]], np.float32)
    gripper = from_lerobot_units(over, GRIPPER_RANGE)[0, 5]
    np.testing.assert_allclose(gripper, GRIPPER_RANGE[1], rtol=1e-6)


def test_joint_feature_names_match_the_dataset_features() -> None:
    names = joint_feature_names(["shoulder_pan", "gripper"])
    assert names == ["shoulder_pan.pos", "gripper.pos"]
    features = lerobot_features(["shoulder_pan", "gripper"], {})
    assert features["observation.state"]["names"] == names
    assert features["action"]["names"] == names
