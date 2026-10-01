from typing import ClassVar

import pytest
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.policies.factory import make_policy_config
from lerobot.utils.constants import ACTION, OBS_STATE

from models.dummy.configuration_dummy import DummyConfig

ACTION_DIM = 6
BATCH = 4


class _Env:
    """The part of an EnvConfig make_policy reads."""

    features: ClassVar[dict] = {
        ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,)),
        "agent_pos": PolicyFeature(type=FeatureType.STATE, shape=(ACTION_DIM,)),
    }
    features_map: ClassVar[dict] = {ACTION: ACTION, "agent_pos": OBS_STATE}


def _policy(**kwargs):
    config = make_policy_config("dummy", device="cpu", **kwargs)
    return make_policy(config, env_cfg=_Env())  # type: ignore[arg-type]


def _act(policy, batch=BATCH):
    preprocessor, postprocessor = make_pre_post_processors(policy.config)
    observation = preprocessor({OBS_STATE: torch.zeros(batch, ACTION_DIM)})
    return postprocessor(policy.select_action(observation))


def test_constant_defaults_to_zeros():
    action = _act(_policy())
    assert torch.equal(action, torch.zeros(BATCH, ACTION_DIM))


def test_constant_sends_value_per_dimension():
    value = [1.0, 2.0, 3.0, 4.0, 5.0, 50.0]
    action = _act(_policy(value=value))
    assert torch.equal(action, torch.tensor(value).expand(BATCH, ACTION_DIM))


def test_random_stays_within_bounds_and_varies():
    low = [-10.0] * (ACTION_DIM - 1) + [0.0]
    high = [10.0] * (ACTION_DIM - 1) + [100.0]
    policy = _policy(mode="random", low=low, high=high)
    first, second = _act(policy, batch=256), _act(policy, batch=256)
    assert ((first >= torch.tensor(low)) & (first <= torch.tensor(high))).all()
    assert not torch.equal(first, second)


def test_random_follows_the_global_seed():
    policy = _policy(mode="random")
    torch.manual_seed(0)
    first = _act(policy)
    torch.manual_seed(0)
    assert torch.equal(first, _act(policy))


def test_action_chunk_holds_one_step():
    policy = _policy()
    chunk = policy.predict_action_chunk({OBS_STATE: torch.zeros(BATCH, ACTION_DIM)})
    assert chunk.shape == (BATCH, 1, ACTION_DIM)


def test_rejects_a_value_of_the_wrong_length():
    with pytest.raises(ValueError, match="value has 2 numbers"):
        _policy(value=[0.0, 0.0])


def test_rejects_low_above_high():
    with pytest.raises(ValueError, match="must not exceed"):
        DummyConfig(device="cpu", low=[1.0], high=[-1.0])


def test_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="constant or random"):
        DummyConfig(device="cpu", mode="sine")  # type: ignore[arg-type]
