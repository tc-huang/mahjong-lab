"""Run in Isaac Lab's environment: the scripted policy over
Mahjong-Reach3-SO101-v1, two environments, on pytest's --physics and
--device."""

import pytest

pytest.importorskip("isaaclab_newton")

from env.mahjong.layout import read_layout
from env.mahjong.scripted.bridge import make_policy
from env.mahjong.scripted.rollout import rollout
from env.mahjong.tools.runtime import make_env, outcome

NUM_TILES = 3
NUM_ENVS = 2
SEED = 0


@pytest.fixture(scope="module")
def outcomes(physics, device):
    """How each environment's first episode ended."""
    layout = read_layout()
    env = make_env(
        NUM_TILES,
        num_envs=NUM_ENVS,
        physics=physics,
        device=device,
        seed=SEED,
        cameras=False,
    )
    try:
        ended: list[str | None] = [None] * NUM_ENVS
        for step in rollout(env, layout, make_policy(env, layout)):
            for e in step.ended:
                if ended[e] is None:
                    ended[e] = outcome(env, e)
            if None not in ended:
                break
        return ended
    finally:
        env.close()


def test_the_policy_succeeds_in_every_first_episode(outcomes):
    assert outcomes == ["success"] * NUM_ENVS
