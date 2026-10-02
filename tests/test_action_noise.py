import numpy as np
import pytest

from env.lightbox.action_noise import OrnsteinUhlenbeckNoise

DT = 1 / 60


def run(noise, steps):
    return np.stack([noise.step() for _ in range(steps)])


def test_starts_at_zero():
    noise = OrnsteinUhlenbeckNoise([0.1], tau=0.5, dt=DT, num_envs=3)

    np.testing.assert_array_equal(noise.value, np.zeros((3, 1)))


def test_settles_at_its_standard_deviation():
    noise = OrnsteinUhlenbeckNoise(
        [0.02, 0.05], tau=0.5, dt=DT, num_envs=64, rng=np.random.default_rng(0)
    )

    values = run(noise, 2000)[200:]

    np.testing.assert_allclose(values.std(axis=(0, 1)), [0.02, 0.05], rtol=0.05)
    np.testing.assert_allclose(values.mean(axis=(0, 1)), [0.0, 0.0], atol=0.005)


def test_correlates_over_tau():
    tau = 0.5
    noise = OrnsteinUhlenbeckNoise(
        [1.0], tau=tau, dt=DT, num_envs=64, rng=np.random.default_rng(1)
    )

    values = run(noise, 2000)[200:, :, 0]
    lag = round(tau / DT)
    correlation = np.corrcoef(values[:-lag].ravel(), values[lag:].ravel())[0, 1]

    assert correlation == pytest.approx(np.exp(-1), abs=0.05)


def test_leaves_dimensions_of_zero_deviation_still():
    noise = OrnsteinUhlenbeckNoise(
        [0.1, 0.0], tau=0.5, dt=DT, num_envs=4, rng=np.random.default_rng(2)
    )

    values = run(noise, 100)

    assert np.all(values[..., 1] == 0.0)
    assert np.all(values[-1, :, 0] != 0.0)


def test_same_seed_gives_the_same_noise():
    def make():
        return OrnsteinUhlenbeckNoise(
            [0.1], tau=0.5, dt=DT, num_envs=2, rng=np.random.default_rng(3)
        )

    np.testing.assert_array_equal(run(make(), 10), run(make(), 10))


@pytest.mark.parametrize("tau", [0.0, -1.0])
def test_rejects_a_non_positive_tau(tau):
    with pytest.raises(ValueError):
        OrnsteinUhlenbeckNoise([0.1], tau=tau, dt=DT, num_envs=1)
