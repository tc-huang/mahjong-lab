import json

import pytest

from env.mahjong.faces import MANIFEST, face, faces, index


def test_the_set_has_42_faces_and_144_tiles():
    manifest = json.loads(MANIFEST.read_text())

    assert len(faces()) == manifest["unique_faces"] == 42
    assert sum(f.count for f in faces()) == manifest["tile_count"] == 144


def test_every_face_has_its_tile_usd():
    for f in faces():
        assert (MANIFEST.parent / "tiles" / f"{f.id}.usda").is_file(), f.id


def test_flowers_and_seasons_come_once_and_the_rest_four_times():
    for f in faces():
        assert f.count == (1 if f.suit in ("flower", "season") else 4), f.id


def test_names_tell_every_face_apart():
    names = [f.name for f in faces()]

    assert len(set(names)) == len(names)


@pytest.mark.parametrize(
    ("face_id", "name"),
    [
        ("characters_1", "One Character"),
        ("characters_2", "Two Characters"),
        ("dots_1", "One Dot"),
        ("dots_9", "Nine Dots"),
        ("bamboo_1", "One Bamboo"),
        ("bamboo_5", "Five Bamboo"),
        ("wind_east", "East Wind"),
        ("dragon_white", "White Dragon"),
        ("flower_plum", "Plum"),
        ("flower_bamboo", "Bamboo Flower"),
        ("season_autumn", "Autumn"),
    ],
)
def test_english_names_follow_the_competition_rules(face_id, name):
    assert face(face_id).name == name


def test_index_is_the_position_in_faces():
    for i, f in enumerate(faces()):
        assert index(f.id) == i
