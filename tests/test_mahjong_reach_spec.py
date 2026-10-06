import math

import pytest

from env.mahjong.tasks.reach.instruction import instruction
from env.mahjong.tasks.reach.spec import ReachSpec


def test_still_is_one_encoder_count_per_control_step():
    assert ReachSpec(num_tiles=1).max_joint_speed_rad_s == pytest.approx(
        2 * math.pi / 4096 * 30
    )


@pytest.mark.parametrize(
    ("face_id", "sentence"),
    [
        ("dots_2", "Point at the Two Dots tile."),
        ("flower_bamboo", "Point at the Bamboo Flower tile."),
        ("dragon_red", "Point at the Red Dragon tile."),
    ],
)
def test_the_instruction_names_the_face(face_id, sentence):
    assert instruction(face_id) == sentence
