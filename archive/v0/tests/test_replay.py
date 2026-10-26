from env.lightbox.replay import parse_episodes


def test_parse_episodes_ranges_and_singles():
    assert parse_episodes("0-2,5", 10) == [0, 1, 2, 5]


def test_parse_episodes_all():
    assert parse_episodes("all", 3) == [0, 1, 2]
