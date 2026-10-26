import pytest

from mahjong_lab.tasks.reach.instruction import instruction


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
