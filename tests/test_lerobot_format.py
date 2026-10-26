import math

import numpy as np

from data.lerobot_format import to_lerobot_units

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
