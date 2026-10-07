"""Run in Isaac Lab's environment: the scripted policy over
Mahjong-Reach3-SO101-v1, two environments, on pytest's --physics and
--device."""

import pytest

pytest.importorskip("isaaclab_newton")

from env.mahjong.layout import read_layout
from env.mahjong.scripted.bridge import actions, make_policy, replan
from env.mahjong.tools.runtime import make_env

NUM_TILES = 3
NUM_ENVS = 2
SEED = 0
OUTCOMES = ("success", "pushed", "wrong_tile", "time_out")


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
        env.reset()
        policy = make_policy(env, layout)
        replan(env, layout, policy, list(range(NUM_ENVS)))
        ended: list[str | None] = [None] * NUM_ENVS
        while None in ended:
            _, _, terminated, truncated, _ = env.step(actions(env, policy))
            done = (terminated | truncated).cpu().nonzero().flatten().tolist()
            for e in done:
                if ended[e] is None:
                    ended[e] = next(
                        name
                        for name in OUTCOMES
                        if bool(env.termination_manager.get_term(name)[e])
                    )
            replan(env, layout, policy, done)
        return ended
    finally:
        env.close()


def test_the_policy_succeeds_in_every_first_episode(outcomes):
    assert outcomes == ["success"] * NUM_ENVS
