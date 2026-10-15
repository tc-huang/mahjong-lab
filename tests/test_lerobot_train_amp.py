import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

STATE = np.arange(6, dtype=np.float32)


@pytest.fixture(scope="module")
def train_amp():
    # Imported by name, as the DataLoader's spawned workers find the
    # dataset's class: scripts/ is on the path they inherit.
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import lerobot_train_amp

    return lerobot_train_amp


@pytest.fixture(scope="module")
def make_dataset(tmp_path_factory):
    """A function that loads a new three-frame LeRobotDataset, its state
    0 to 5, its actions 0."""
    from lerobot.datasets import LeRobotDataset

    root = tmp_path_factory.mktemp("noise") / "ds"
    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": None},
        "action": {"dtype": "float32", "shape": (6,), "names": None},
    }
    dataset = LeRobotDataset.create(
        "local/noise", 30, features=features, root=root, use_videos=False
    )
    for _ in range(3):
        dataset.add_frame(
            {
                "observation.state": STATE,
                "action": np.zeros(6, np.float32),
                "task": "pick",
            }
        )
    dataset.save_episode()
    dataset.finalize()
    return lambda: LeRobotDataset("local/noise", root=root)


def test_state_noise_moves_the_arm_only(train_amp, make_dataset):
    dataset = train_amp.with_state_noise(make_dataset(), 4.0)
    states = torch.stack([dataset[i % 3]["observation.state"] for i in range(3000)])
    moved = states - torch.from_numpy(STATE)
    assert moved[:, :5].std(0) == pytest.approx(torch.full((5,), 4.0), rel=0.1)
    assert (moved[:, 5] == 0).all()
    assert (dataset[1]["action"] == 0).all()
    assert len(dataset) == 3 and dataset.meta.total_episodes == 1


def test_noisy_train_split_leaves_the_eval_split(train_amp, make_dataset):
    train_set, eval_set = train_amp.noisy_train_split(
        lambda cfg: (make_dataset(), make_dataset()), 2.0
    )(None)
    assert (train_set[0]["observation.state"] != torch.from_numpy(STATE)).any()
    assert (eval_set[0]["observation.state"] == torch.from_numpy(STATE)).all()


def test_state_noise_survives_spawned_workers(train_amp, make_dataset):
    dataset = train_amp.with_state_noise(make_dataset(), 3.0)
    # Round-trips the test's own dataset, as the DataLoader hands it to a
    # worker; nothing from outside is unpickled.
    copy = pickle.loads(pickle.dumps(dataset))
    assert type(copy).__name__ == "NoisyStateDataset"
    assert copy.state_noise_deg == 3.0
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=3, num_workers=2, multiprocessing_context="spawn"
    )
    batch = next(iter(loader))
    assert (batch["observation.state"][:, :5] != torch.from_numpy(STATE[:5])).all()
    assert (batch["observation.state"][:, 5] == 5).all()


def test_state_noise_takes_a_lerobot_dataset_only(train_amp):
    with pytest.raises(TypeError):
        train_amp.with_state_noise([{"observation.state": torch.zeros(6)}], 1.0)


def test_compile_layers_wraps_the_layer_functions(train_amp, monkeypatch):
    import torch._dynamo
    from lerobot.policies.pi05 import modeling_pi05
    from transformers.models.siglip import modeling_siglip

    layer = modeling_siglip.SiglipEncoderLayer
    gemma, siglip = modeling_pi05.compute_layer_complete, layer.forward
    monkeypatch.setattr(modeling_pi05, "compute_layer_complete", gemma)
    monkeypatch.setattr(layer, "forward", siglip)
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 8)
    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", 8)
    train_amp.compile_layers()
    compiled = modeling_pi05.compute_layer_complete
    assert compiled is not gemma and compiled._torchdynamo_orig_callable is gemma
    assert layer.forward._torchdynamo_orig_callable is siglip
    assert torch._dynamo.config.recompile_limit == 64


def test_clip_by_dot_matches_clip_grad_norm(train_amp):
    torch.manual_seed(0)
    shapes = [(64, 32), (32,), (8, 4, 3)]
    ours = [torch.nn.Parameter(torch.zeros(s)) for s in shapes]
    theirs = [torch.nn.Parameter(torch.zeros(s)) for s in shapes]
    for a, b in zip(ours, theirs, strict=True):
        a.grad = torch.randn(a.shape) * 0.3
        b.grad = a.grad.clone()
    ours.append(torch.nn.Parameter(torch.zeros(3)))  # no gradient: skipped
    norm = train_amp.clip_grad_norm_by_dot(ours, 1.0)
    expected = torch.nn.utils.clip_grad_norm_(theirs, 1.0)
    torch.testing.assert_close(norm, expected)
    for a, b in zip(ours, theirs, strict=False):
        torch.testing.assert_close(a.grad, b.grad)


def test_clip_by_dot_leaves_a_small_gradient(train_amp):
    p = torch.nn.Parameter(torch.zeros(4))
    p.grad = torch.full((4,), 0.1)
    norm = train_amp.clip_grad_norm_by_dot([p], 1.0)
    torch.testing.assert_close(norm, torch.tensor(0.2))
    torch.testing.assert_close(p.grad, torch.full((4,), 0.1))


def test_saving_empties_the_mps_cache_first(train_amp, monkeypatch):
    calls = []
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("empty"))
    save = train_amp.emptying_mps_cache(lambda **kw: calls.append(("save", kw)))
    save(step=3)
    assert calls == ["sync", "empty", ("save", {"step": 3})]


def fake_meta() -> SimpleNamespace:
    """The dataset metadata make_policy reads its features from."""
    video = {
        "dtype": "video",
        "shape": (480, 640, 3),
        "names": ["height", "width", "channels"],
    }
    return SimpleNamespace(
        features={
            "observation.state": {"dtype": "float32", "shape": (6,), "names": None},
            "observation.images.front_cam": dict(video),
            "observation.images.gripper_cam": dict(video),
            "action": {"dtype": "float32", "shape": (6,), "names": None},
        }
    )


def checkpoint(tmp_path, steps):
    """A pi05_base-like checkpoint: openpi's cameras in its config.json, the
    given preprocessor steps."""
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "type": "pi05",
                "input_features": {
                    "observation.images.base_0_rgb": {
                        "type": "VISUAL",
                        "shape": [3, 224, 224],
                    },
                    "observation.state": {"type": "STATE", "shape": [32]},
                },
            }
        )
    )
    (tmp_path / "policy_preprocessor.json").write_text(json.dumps({"steps": steps}))
    return str(tmp_path)


def test_the_split_images_join_the_datasets_inputs(train_amp, tmp_path):
    from lerobot.configs.types import FeatureType
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    from env.lightbox.split_camera import NAME, SplitCameraProcessorStep

    step = SplitCameraProcessorStep(padded=["observation.images.gripper_cam"])
    path = checkpoint(
        tmp_path,
        [
            {"registry_name": "rename_observations_processor", "config": {}},
            {"registry_name": NAME, "config": step.get_config()},
        ],
    )
    seen = []
    make = train_amp.with_split_images(
        lambda cfg, ds_meta=None: seen.append(dict(cfg.input_features))
    )
    make(cfg=PI05Config(pretrained_path=path), ds_meta=fake_meta())
    assert list(seen[0]) == [
        "observation.state",
        "observation.images.front_cam",
        "observation.images.front_cam_right",
        "observation.images.gripper_cam",
    ]
    assert seen[0]["observation.state"].shape == (6,)
    assert seen[0]["observation.images.front_cam_right"].type is FeatureType.VISUAL
    for key in ("front_cam", "front_cam_right", "gripper_cam"):
        assert seen[0][f"observation.images.{key}"].shape == (3, 224, 224)


def test_without_a_split_step_or_with_features_given_nothing_changes(
    train_amp, tmp_path
):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    plain = checkpoint(
        tmp_path, [{"registry_name": "rename_observations_processor", "config": {}}]
    )
    seen = []
    make = train_amp.with_split_images(
        lambda cfg, ds_meta=None: seen.append(dict(cfg.input_features))
    )
    make(cfg=PI05Config(pretrained_path=plain), ds_meta=fake_meta())
    make(cfg=PI05Config(), ds_meta=fake_meta())
    given = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,))}
    make(
        cfg=PI05Config(pretrained_path=plain, input_features=dict(given)),
        ds_meta=fake_meta(),
    )
    assert seen == [{}, {}, given]
