import numpy as np
import pytest

from analysis.compare_renders import compare, psnr, strip


def capture(physics: str, frames: np.ndarray, joint: float = 0.0) -> dict:
    n = len(frames)
    return {
        "physics": physics,
        "task": "tray",
        "faces": "twos",
        "num_tiles": 7,
        "seed": 5_000_000,
        "hold_steps": 15,
        "front_cam": frames,
        "gripper_cam": frames,
        "joint_pos": np.full((n, 6), joint),
        "tile_pos": np.zeros((n, 7, 3)),
    }


def test_equal_captures_differ_nowhere():
    frames = np.random.default_rng(0).integers(0, 256, (2, 4, 4, 3), np.uint8)
    out = compare(capture("a", frames), capture("b", frames))

    assert out["front_cam"]["mean_abs"] == 0
    assert out["front_cam"]["psnr_db"] == float("inf")
    assert out["joint_deg"]["max"] == 0


def test_a_brighter_render_shows_as_its_offset():
    frames = np.full((2, 4, 4, 3), 100, np.uint8)
    out = compare(capture("a", frames), capture("b", frames + 10, joint=np.pi / 180))

    assert out["front_cam"]["mean_abs"] == 10
    assert out["front_cam"]["brightness"] == [100, 110]
    assert out["joint_deg"]["max"] == pytest.approx(1)
    assert psnr(frames, frames + 10) == pytest.approx(28.13, abs=0.01)


def test_captures_of_other_scenes_are_refused():
    frames = np.zeros((1, 4, 4, 3), np.uint8)
    other = capture("b", frames) | {"seed": 1}

    with pytest.raises(ValueError, match="seed"):
        compare(capture("a", frames), other)


def test_the_strip_is_both_frames_and_their_difference():
    a = np.zeros((2, 3, 3), np.uint8)
    b = np.full((2, 3, 3), 10, np.uint8)

    assert strip(a, b).shape == (2, 9, 3)
    assert strip(a, b)[0, -1, 0] == 40
