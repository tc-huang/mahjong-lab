"""Temporally correlated noise to perturb a policy's actions with.

For DART-style data collection (Laskey et al., "DART: Noise Injection for
Robust Imitation Learning", CoRL 2017): an expert's actions are perturbed
while it demonstrates, and each step is labeled with the action it intended.
The perturbations take the robot off the expert's path, and the labels show
the way back. This module only makes the noise; the runner decides what it
perturbs and records the labels.

Noise drawn independently at each control step hardly moves a position
controlled arm, as its drives filter it out. Ornstein-Uhlenbeck noise drifts
for about its correlation time, long enough to take the arm off its path.
"""

import numpy as np


class OrnsteinUhlenbeckNoise:
    """Per-environment Ornstein-Uhlenbeck noise, from zero, settling at
    standard deviation std per dimension; successive values correlate as
    exp(-lag / tau)."""

    def __init__(
        self,
        std,
        tau: float,
        dt: float,
        num_envs: int,
        rng: np.random.Generator | None = None,
    ):
        """std: per dimension, a dimension of 0 stays 0. tau and dt: the
        correlation time and the time between steps, in seconds."""
        if tau <= 0 or dt <= 0:
            raise ValueError(f"tau and dt must be positive, got {tau} and {dt}")
        self.std = np.asarray(std, dtype=float)
        self.decay = np.exp(-dt / tau)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.value = np.zeros((num_envs, self.std.size))

    def step(self) -> np.ndarray:
        """Advance every environment's noise by dt; returns (num_envs, dims)."""
        shock = self.rng.standard_normal(self.value.shape)
        self.value = (
            self.decay * self.value + np.sqrt(1 - self.decay**2) * self.std * shock
        )
        return self.value.copy()
