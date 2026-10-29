"""Run in Isaac Lab's environment, which has Newton."""

import pytest

pytest.importorskip("newton")

from mahjong_lab.layout import read_layout, read_reach
from mahjong_lab.scripted.kinematics import ArmKinematics
from mahjong_lab.scripts.check_reach import pan_distance, unreached


def test_no_collider_of_newtons_gripper_sits_below_the_tip():
    assert ArmKinematics(read_layout(), batch=1).tip_is_lowest()


@pytest.mark.sim
def test_the_tip_reaches_a_5_mm_grid_within_the_radius():
    # On a 20 mm grid, starting from a neighbor's pose no longer helps, and
    # one point within the radius the 1 mm grid reaches went unreached.
    missed = pan_distance(read_layout(), unreached(stride=5))

    assert (missed > read_reach().radius_from_pan_axis).all()
