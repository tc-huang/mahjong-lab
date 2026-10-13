import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def train_amp():
    path = Path(__file__).parents[1] / "scripts" / "lerobot_train_amp.py"
    spec = importlib.util.spec_from_file_location("lerobot_train_amp", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Frames:
    """A dataset of one fixed item, as LeRobotDataset gives them."""

    meta = "kept"

    def __init__(self):
        self.state = torch.arange(6, dtype=torch.float32)

    def __getitem__(self, idx):
        return {"observation.state": self.state, "action": torch.ones(6), "index": idx}

    def __len__(self):
        return 1


def test_state_noise_moves_the_arm_only(train_amp):
    dataset = train_amp.with_state_noise(Frames(), 4.0)
    items = [dataset[0] for _ in range(4000)]
    states = torch.stack([i["observation.state"] for i in items])
    moved = states - torch.arange(6, dtype=torch.float32)
    assert moved[:, :5].std(0) == pytest.approx(torch.full((5,), 4.0), rel=0.1)
    assert (moved[:, 5] == 0).all()
    assert all((i["action"] == 1).all() for i in items)
    # The dataset's own state is not changed in place.
    assert (dataset.state == torch.arange(6)).all()
    assert isinstance(dataset, Frames)
    assert dataset.meta == "kept"


def test_noisy_train_split_leaves_the_eval_split(train_amp):
    def make(cfg):
        return Frames(), Frames()

    train_set, eval_set = train_amp.noisy_train_split(make, 2.0)(None)
    assert (train_set[0]["observation.state"] != torch.arange(6)).any()
    assert (eval_set[0]["observation.state"] == torch.arange(6)).all()


def test_state_noise_on_a_lerobot_dataset(train_amp, tmp_path):
    from lerobot.datasets import LeRobotDataset

    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": None},
        "action": {"dtype": "float32", "shape": (6,), "names": None},
    }
    root = tmp_path / "ds"
    dataset = LeRobotDataset.create(
        "local/noise", 30, features=features, root=root, use_videos=False
    )
    for _ in range(3):
        dataset.add_frame(
            {
                "observation.state": np.zeros(6, np.float32),
                "action": np.zeros(6, np.float32),
                "task": "pick",
            }
        )
    dataset.save_episode()
    dataset.finalize()
    dataset = LeRobotDataset("local/noise", root=root)
    noisy = train_amp.with_state_noise(dataset, 3.0)
    item = noisy[1]
    assert isinstance(noisy, LeRobotDataset)
    assert len(noisy) == 3 and noisy.meta.total_episodes == 1
    assert (item["observation.state"][:5] != 0).all()
    assert item["observation.state"][5] == 0
    assert (item["action"] == 0).all()
