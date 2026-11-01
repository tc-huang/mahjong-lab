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

import numpy as np

from analysis.grasp_probe import aim_error, grasp_frame, phase


def test_grasp_frame_is_where_the_gripper_closes_past_halfway():
    gripper = np.array([80.0, 80.0, 70.0, 40.0, 10.0, 10.0, 60.0])

    assert grasp_frame(gripper) == 3


def test_grasp_frame_without_closing():
    assert grasp_frame(np.full(5, 80.0)) == -1


def test_phase_brackets_the_grasp():
    assert phase(10, 40) == "approach"
    assert phase(25, 40) == "grasp"
    assert phase(55, 40) == "grasp"
    assert phase(56, 40) == "carry_place"


def test_aim_error_compares_the_arm_at_the_grasp():
    actions = np.zeros((50, 3))
    actions[30] = [1.0, 2.0, 50.0]
    chunk = np.zeros((20, 3))
    chunk[10] = [2.0, 0.0, 0.0]

    np.testing.assert_allclose(aim_error(chunk, actions, t=20, grasp=30), [1.0, 2.0])


def test_aim_error_needs_the_chunk_to_reach_the_grasp():
    actions = np.zeros((50, 3))
    chunk = np.zeros((5, 3))

    assert aim_error(chunk, actions, t=20, grasp=30) is None
    assert aim_error(chunk, actions, t=30, grasp=30) is None
    assert aim_error(chunk, actions, t=0, grasp=-1) is None
