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

from analysis.instruction_probe import (
    endpoint_change,
    mean_pairwise_change,
    open_loop_error,
)


def chunk(*last):
    out = np.zeros((3, len(last)))
    out[-1] = last
    return out


def test_endpoint_change_leaves_out_the_gripper():
    assert endpoint_change(chunk(0, 0, 50), chunk(2, 4, 0)) == 3.0


def test_open_loop_error_averages_the_whole_chunk():
    a = np.zeros((2, 3))
    b = np.array([[1.0, 3.0, 9.0], [0.0, 0.0, 9.0]])

    assert open_loop_error(a, b) == 1.0


def test_mean_pairwise_change():
    chunks = [chunk(0, 0), chunk(2, 2), chunk(4, 4)]

    assert mean_pairwise_change(chunks) == (2 + 4 + 2) / 3
