"""Run in Isaac Lab's environment: the cameras' frame after a reset shows
the episode it starts, not the last one, on pytest's --physics and
--device."""

import pytest

pytest.importorskip("isaaclab_newton")

import numpy as np
import torch

from mahjong_lab.runtime import reach_cfg

pytestmark = pytest.mark.sim

STILL = 5.0
"""The most two front_cam frames of a held arm differ, as the mean absolute
difference of their 0 to 255 values; a stale frame differs by about 36."""


@pytest.fixture(scope="module")
def frames(physics, device, mirabilis):
    """front_cam frames of an env whose episode ends after 6 control steps,
    from its reset on, the arm held where the reset puts it, and the step
    whose reset began the second episode."""
    from isaaclab.envs import ManagerBasedRLEnv

    cfg = reach_cfg(
        5, num_envs=1, physics=physics, device=device, seed=11, mirabilis=mirabilis
    )
    cfg.episode_length_s = 0.2
    env = ManagerBasedRLEnv(cfg)
    try:
        with torch.inference_mode():
            obs, _ = env.reset()
            shots = [obs["images"]["front_cam"][0].float().cpu().numpy()]
            hold = obs["policy"].clone()
            reset_at = None
            for step in range(1, 9):
                obs, _, terminated, truncated, _ = env.step(hold)
                shots.append(obs["images"]["front_cam"][0].float().cpu().numpy())
                if reset_at is None and bool((terminated | truncated)[0]):
                    reset_at = step
        yield shots, reset_at
    finally:
        env.close()


def difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


def test_the_first_frame_shows_the_first_episode(frames):
    shots, _ = frames

    assert difference(shots[0], shots[1]) < STILL


def test_the_frame_after_a_reset_shows_the_next_episode(frames):
    shots, reset_at = frames

    assert reset_at is not None
    assert difference(shots[reset_at - 1], shots[reset_at]) > STILL
    assert difference(shots[reset_at], shots[reset_at + 1]) < STILL
