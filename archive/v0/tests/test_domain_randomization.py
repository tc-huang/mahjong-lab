import numpy as np
import pytest

from env.lightbox.domain_randomization import (
    ARM_START_DEG,
    GROUPS,
    TUBE_CCT_K,
    TUBE_EXPOSURE_EV,
    Bounds,
    draw,
)

BOUNDS = Bounds(
    side_cam_shift_m=(0.02, 0.02, 0.01),
    side_cam_turn_rad=(0.05, 0.05, 0.05),
    room_lux=(300.0, 1000.0),
    room_cct_k=(2700.0, 6500.0),
)


def test_off_draws_nothing():
    assert draw([], BOUNDS, 4, seed=0) == {}


def test_values_stay_in_their_ranges():
    out = draw(GROUPS, BOUNDS, 200, seed=0)

    assert (np.abs(out["side_cam_shift_m"]) <= BOUNDS.side_cam_shift_m).all()
    assert (np.abs(out["side_cam_turn_rad"]) <= BOUNDS.side_cam_turn_rad).all()
    assert out["tube_exposure_ev"].min() >= TUBE_EXPOSURE_EV[0]
    assert out["tube_exposure_ev"].max() <= TUBE_EXPOSURE_EV[1]
    assert TUBE_CCT_K[0] <= out["tube_cct_k"].min()
    assert out["tube_cct_k"].max() <= TUBE_CCT_K[1]
    assert 300.0 <= out["room_lux"][0] <= 1000.0
    assert (np.abs(out["arm_start_rad"]) <= np.radians(ARM_START_DEG)).all()


def test_environments_differ_but_share_the_room_light():
    out = draw(["light"], BOUNDS, 4, seed=0)

    assert len(set(out["tube_cct_k"])) == 4
    assert len(set(out["room_lux"])) == 1 and len(set(out["room_cct_k"])) == 1


def test_a_group_draws_the_same_with_or_without_the_others():
    alone = draw(["arm"], BOUNDS, 4, seed=3)
    together = draw(GROUPS, BOUNDS, 4, seed=3)

    np.testing.assert_array_equal(alone["arm_start_rad"], together["arm_start_rad"])


def test_an_environment_draws_the_same_however_many_there_are():
    few = draw(GROUPS, BOUNDS, 2, seed=5)
    many = draw(GROUPS, BOUNDS, 8, seed=5)

    for name, values in few.items():
        np.testing.assert_array_equal(values, many[name][:2], err_msg=name)


def test_seeds_differ():
    a = draw(["camera"], BOUNDS, 4, seed=0)["side_cam_shift_m"]
    b = draw(["camera"], BOUNDS, 4, seed=1)["side_cam_shift_m"]

    assert not np.allclose(a, b)


def test_unknown_group():
    with pytest.raises(ValueError):
        draw(["texture"], BOUNDS, 4, seed=0)
