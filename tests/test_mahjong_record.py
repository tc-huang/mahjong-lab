"""Run in Isaac Lab's environment, which env.mahjong.tools.record imports:
which chunks a dataset still needs."""

import pytest

pytest.importorskip("isaaclab_newton")

from env.mahjong.tools.record import Chunk, chunks


def test_a_new_dataset_needs_every_chunk():
    assert chunks(0, 250, 100, seed=0) == [
        Chunk(0, 0, 100),
        Chunk(1, 1, 100),
        Chunk(2, 2, 50),
    ]


def test_resumes_after_the_chunks_done():
    assert chunks(200, 250, 100, seed=5) == [Chunk(2, 7, 50)]


def test_skips_a_chunk_cut_short_rather_than_record_its_seed_again():
    assert chunks(130, 250, 100, seed=0) == [Chunk(2, 2, 100), Chunk(3, 3, 20)]


def test_a_full_dataset_needs_none():
    assert chunks(250, 250, 100, seed=0) == []
