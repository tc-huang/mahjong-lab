import numpy as np
import pytest
import torch
from lerobot.envs.utils import env_to_policy_features
from lerobot.utils.constants import OBS_STATE

from data.lerobot_format import from_lerobot_units, to_lerobot_units
from mahjong_lab.lerobot_plugin.mahjong_env import (
    ActionFromLeRobotUnits,
    MahjongEnv,
    StateToLeRobotUnits,
)

GRIPPER_RANGE = np.array([-0.174533, 1.7453292])


def test_lerobot_units_round_trip():
    q = np.array([[0.1, -0.5, 1.2, -1.5, 0.3, 0.8]], np.float32)
    values = to_lerobot_units(q, GRIPPER_RANGE)
    np.testing.assert_allclose(values[0, :5], np.degrees(q[0, :5]), rtol=1e-6)
    np.testing.assert_allclose(from_lerobot_units(values, GRIPPER_RANGE), q, atol=1e-6)
    over = np.array([[0, 0, 0, 0, 0, 150.0]], np.float32)
    assert from_lerobot_units(over, GRIPPER_RANGE)[0, 5] == pytest.approx(
        GRIPPER_RANGE[1]
    )


def test_mahjong_processors_convert_units():
    q = torch.tensor([[0.1, -0.5, 1.2, -1.5, 0.3, 0.8]])
    state = StateToLeRobotUnits(tuple(GRIPPER_RANGE)).observation(
        {OBS_STATE: q.clone()}
    )
    np.testing.assert_allclose(
        state[OBS_STATE].numpy(), to_lerobot_units(q.numpy(), GRIPPER_RANGE), rtol=1e-6
    )
    back = ActionFromLeRobotUnits(tuple(GRIPPER_RANGE)).action(state[OBS_STATE])
    np.testing.assert_allclose(back.numpy(), q.numpy(), atol=1e-6)


def test_mahjong_env_config_features():
    features = env_to_policy_features(MahjongEnv())
    assert features["observation.images.front_cam"].shape == (3, 480, 640)
    assert features["observation.images.gripper_cam"].shape == (3, 480, 640)
    assert features["observation.state"].shape == (6,)
    assert features["action"].shape == (6,)
