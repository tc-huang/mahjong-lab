# Copyright 2026 HUANG TZU-CHUN
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from accelerate import Accelerator


@pytest.fixture(scope="module")
def train_mahjong():
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "train"))
    import lerobot_train_mahjong

    return lerobot_train_mahjong


def test_clip_by_dot_matches_clip_grad_norm(train_mahjong):
    torch.manual_seed(0)
    shapes = [(64, 32), (32,), (8, 4, 3)]
    ours = [torch.nn.Parameter(torch.zeros(s)) for s in shapes]
    theirs = [torch.nn.Parameter(torch.zeros(s)) for s in shapes]
    for a, b in zip(ours, theirs, strict=True):
        a.grad = torch.randn(a.shape) * 0.3
        b.grad = a.grad.clone()
    ours.append(torch.nn.Parameter(torch.zeros(3)))  # no gradient: skipped
    norm = train_mahjong.clip_grad_norm_by_dot(ours, 1.0)
    expected = torch.nn.utils.clip_grad_norm_(theirs, 1.0)
    torch.testing.assert_close(norm, expected)
    for a, b in zip(ours, theirs, strict=False):
        torch.testing.assert_close(a.grad, b.grad)


def test_clip_by_dot_leaves_a_small_gradient(train_mahjong):
    p = torch.nn.Parameter(torch.zeros(4))
    p.grad = torch.full((4,), 0.1)
    norm = train_mahjong.clip_grad_norm_by_dot([p], 1.0)
    torch.testing.assert_close(norm, torch.tensor(0.2))
    torch.testing.assert_close(p.grad, torch.full((4,), 0.1))


def test_saving_empties_the_mps_cache_first(train_mahjong, monkeypatch):
    calls = []
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("empty"))
    save = train_mahjong.emptying_mps_cache(lambda **kw: calls.append(("save", kw)))
    save(step=3)
    assert calls == ["sync", "empty", ("save", {"step": 3})]


@pytest.mark.parametrize("mps_training", [False, True])
def test_mps_fixes_are_applied_only_to_mps_training(
    train_mahjong, monkeypatch, mps_training
):
    make_policy = lambda *args, **kwargs: None
    save_checkpoint = lambda *args, **kwargs: None
    clip = Accelerator.clip_grad_norm_
    monkeypatch.setattr(train_mahjong.lerobot_train, "main", lambda: None)
    monkeypatch.setattr(train_mahjong.lerobot_train, "make_policy", make_policy)
    monkeypatch.setattr(train_mahjong.lerobot_train, "save_checkpoint", save_checkpoint)
    monkeypatch.setattr(Accelerator, "clip_grad_norm_", clip)
    monkeypatch.setenv("MAHJONG_MPS_TRAINING", "1" if mps_training else "0")

    train_mahjong.main()

    assert train_mahjong.lerobot_train.make_policy is not make_policy
    assert (Accelerator.clip_grad_norm_ is train_mahjong.clip_on_mps) == mps_training
    assert (train_mahjong.lerobot_train.save_checkpoint is not save_checkpoint) == (
        mps_training
    )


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


def test_the_split_images_join_the_datasets_inputs(train_mahjong, tmp_path):
    from lerobot.configs.types import FeatureType
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    from models.split_camera import NAME, SplitCameraProcessorStep

    step = SplitCameraProcessorStep(padded=["observation.images.gripper_cam"])
    path = checkpoint(
        tmp_path,
        [
            {"registry_name": "rename_observations_processor", "config": {}},
            {"registry_name": NAME, "config": step.get_config()},
        ],
    )
    seen = []
    make = train_mahjong.with_split_images(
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
    train_mahjong, tmp_path
):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    plain = checkpoint(
        tmp_path, [{"registry_name": "rename_observations_processor", "config": {}}]
    )
    seen = []
    make = train_mahjong.with_split_images(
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


def test_freezing_the_language_model_leaves_siglip_and_the_expert_training(
    train_mahjong,
):
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch

    with torch.device("meta"):
        model = PI05Pytorch(PI05Config())
    assert sum(p.numel() for p in model.parameters()) == 4_143_404_816

    frozen, trainable = train_mahjong.freeze_language_model(model)

    # Gemma 2B's layers and norm, embed_tokens and the untied lm_head.
    assert frozen == 1_981_884_416 + 2 * 526_647_296
    assert trainable == 1_108_225_808
    learning = {n for n, p in model.named_parameters() if p.requires_grad}
    assert learning
    for name in learning:
        assert ".language_model." not in name
        assert ".paligemma.lm_head." not in name
    for part in ("vision_tower", "multi_modal_projector", "gemma_expert"):
        assert any(part in name for name in learning)
    for part in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
        assert any(name.startswith(part) for name in learning)


def test_freezing_needs_a_pi05_language_model(train_mahjong):
    with pytest.raises(ValueError, match="FREEZE_LANGUAGE_MODEL"):
        train_mahjong.freeze_language_model(torch.nn.Linear(2, 2))


@pytest.mark.parametrize("freeze", [False, True])
def test_the_language_model_is_frozen_only_when_asked(
    train_mahjong, monkeypatch, freeze
):
    made = torch.nn.Module()
    made.model = torch.nn.Module()
    made.model.paligemma = torch.nn.Module()
    made.model.paligemma.lm_head = torch.nn.Linear(2, 2)
    made.model.expert = torch.nn.Linear(2, 2)
    monkeypatch.setattr(train_mahjong.lerobot_train, "main", lambda: None)
    monkeypatch.setattr(
        train_mahjong.lerobot_train, "make_policy", lambda *a, **k: made
    )
    monkeypatch.setenv("MAHJONG_MPS_TRAINING", "0")
    if freeze:
        monkeypatch.setenv("FREEZE_LANGUAGE_MODEL", "1")
    else:
        monkeypatch.delenv("FREEZE_LANGUAGE_MODEL", raising=False)

    train_mahjong.main()
    policy = train_mahjong.lerobot_train.make_policy(
        cfg=SimpleNamespace(pretrained_path=None, input_features={})
    )

    assert policy is made
    assert made.model.paligemma.lm_head.weight.requires_grad is not freeze
    assert made.model.expert.weight.requires_grad


def resumed_checkpoint(tmp_path, groups):
    step = tmp_path / "checkpoints" / "008000"
    (step / "pretrained_model").mkdir(parents=True)
    (step / "training_state").mkdir()
    config = step / "pretrained_model" / "train_config.json"
    config.write_text("{}")
    saved = step / "training_state" / "optimizer_param_groups.json"
    saved.write_text(json.dumps(groups))
    return config, saved


def test_a_resume_gives_the_saved_groups_the_runs_fused(train_mahjong, tmp_path):
    config, saved = resumed_checkpoint(tmp_path, [{"lr": 1e-5, "fused": None}])
    argv = ["--optimizer.fused=true", "--resume=true", f"--config_path={config}"]
    assert train_mahjong.match_saved_fused(argv)
    assert json.loads(saved.read_text()) == [{"lr": 1e-5, "fused": True}]
    assert not train_mahjong.match_saved_fused(argv)


def test_fused_is_left_alone_off_a_resume_or_already_set(train_mahjong, tmp_path):
    config, saved = resumed_checkpoint(tmp_path, [{"fused": None}])
    fresh = ["--optimizer.fused=true", f"--config_path={config}"]
    assert not train_mahjong.match_saved_fused(fresh)
    unset = ["--resume=true", f"--config_path={config}"]
    assert not train_mahjong.match_saved_fused(unset)
    assert json.loads(saved.read_text()) == [{"fused": None}]
    config, saved = resumed_checkpoint(tmp_path / "b", [{"fused": False}])
    argv = ["--optimizer.fused=true", "--resume=true", f"--config_path={config}"]
    assert not train_mahjong.match_saved_fused(argv)
    assert json.loads(saved.read_text()) == [{"fused": False}]
