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

"""Run in Isaac Lab's environment, which has Newton."""

import math

import numpy as np
import pytest

pytest.importorskip("newton")

from mahjong_lab.layout import read_layout, read_reach
from mahjong_lab.scripts.check_camera_stand import (
    MIN_CLEARANCE,
    X_STEP,
    box_distance,
    far_targets,
    lays,
    measure,
)


def test_box_distance_is_negative_inside_and_the_gap_outside():
    points = np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 1.25], [2.0, 1.5, 0.5]])

    distance = box_distance(points, (0, 0, 0), (1, 1, 1))

    assert distance == pytest.approx([-0.5, 0.25, math.hypot(1, 0.5)])


def test_far_targets_lie_where_the_sampler_lays_tiles_and_no_farther():
    layout, radius = read_layout(), read_reach().radius_from_pan_axis

    targets = far_targets(layout, radius, lateral_step=0.06, yaw_step=math.radians(45))

    assert any(t.y == pytest.approx(layout.pad.center_xy[1]) for t in targets)
    for t in targets:
        assert lays(layout, radius, np.array([t.x, t.y]), t.yaw)
        assert not lays(layout, radius, np.array([t.x + X_STEP, t.y]), t.yaw)


@pytest.mark.sim
def test_the_arm_clears_the_stand_at_the_middle_of_the_far_edge():
    # The center line's targets come nearest the post; the full check, every
    # 2 cm across the pad, takes minutes.
    layout = read_layout()
    targets = [
        t
        for t in far_targets(
            layout, read_reach().radius_from_pan_axis, 0.02, math.radians(30)
        )
        if t.y == pytest.approx(layout.pad.center_xy[1])
    ]

    nearest = measure(layout, targets, seeds=4)

    assert min(n.clearance for n in nearest.values()) >= MIN_CLEARANCE
