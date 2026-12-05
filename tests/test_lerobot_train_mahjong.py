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


def test_a_rebuilt_preprocessor_gets_the_checkpoints_split_step(
    train_mahjong, tmp_path
):
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    from models.split_camera import NAME, SplitCameraProcessorStep

    saved = SplitCameraProcessorStep(padded=["observation.images.gripper_cam"])
    split = tmp_path / "split"
    split.mkdir()
    checkpoint(
        split,
        [
            {"registry_name": "rename_observations_processor", "config": {}},
            {"registry_name": NAME, "config": saved.get_config()},
        ],
    )
    first, last = object(), object()

    def rebuilt(policy_cfg, pretrained_path=None, **kwargs):
        return SimpleNamespace(steps=[first, last]), "post"

    make = train_mahjong.with_split_processor(rebuilt)
    pre, post = make(policy_cfg=PI05Config(pretrained_path=str(split)))
    assert post == "post"
    assert pre.steps[0] is first and pre.steps[2] is last
    assert isinstance(pre.steps[1], SplitCameraProcessorStep)
    assert pre.steps[1].get_config() == saved.get_config()


def test_processors_with_a_split_step_or_none_saved_are_left_alone(
    train_mahjong, tmp_path
):
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    from models.split_camera import NAME, SplitCameraProcessorStep

    split = tmp_path / "split"
    split.mkdir()
    checkpoint(split, [{"registry_name": NAME, "config": {}}])
    plain = tmp_path / "plain"
    plain.mkdir()
    checkpoint(
        plain, [{"registry_name": "rename_observations_processor", "config": {}}]
    )
    loaded = [object(), SplitCameraProcessorStep(), object()]
    keep = train_mahjong.with_split_processor(
        lambda **kw: (SimpleNamespace(steps=list(loaded)), "post")
    )
    assert keep(policy_cfg=PI05Config(pretrained_path=str(split)))[0].steps == loaded
    steps = [object(), object()]
    make = train_mahjong.with_split_processor(
        lambda **kw: (SimpleNamespace(steps=list(steps)), "post")
    )
    for cfg in (PI05Config(pretrained_path=str(plain)), PI05Config()):
        assert make(policy_cfg=cfg)[0].steps == steps


def test_spread_keeps_both_ends_and_all_when_asked_for_more(train_mahjong):
    assert train_mahjong.spread(5, 101) == [0, 25, 50, 75, 100]
    assert train_mahjong.spread(10, 4) == [0, 1, 2, 3]


def test_eval_samples_are_spread_over_all_held_out_frames(train_mahjong):
    seen = []
    cfg = SimpleNamespace(max_eval_samples=4)

    def make(cfg, dataset, eval_dataset, step, parallel_dims):
        seen.append(cfg.max_eval_samples)
        return "train", torch.utils.data.DataLoader(list(range(1000)), batch_size=3)

    train, evaluation = train_mahjong.with_spread_eval(make)(cfg, "d", "e", 0, None)
    assert seen == [0] and cfg.max_eval_samples == 4
    assert train == "train"
    assert list(evaluation.dataset) == [0, 333, 666, 999]
    assert evaluation.batch_size == 3


def test_eval_without_a_cap_or_held_out_data_is_left_alone(train_mahjong):
    calls = []

    def make(cfg, *args):
        calls.append(cfg.max_eval_samples)
        return "train", None

    wrapped = train_mahjong.with_spread_eval(make)
    assert wrapped(SimpleNamespace(max_eval_samples=0), 1, 2, 3, 4) == ("train", None)
    assert wrapped(SimpleNamespace(max_eval_samples=8), 1, 2, 3, 4) == ("train", None)
    assert calls == [0, 0]


@pytest.mark.parametrize(
    "kind, dtype", [("smolvla", torch.float32), ("act", torch.bfloat16)]
)
def test_only_a_smolvlas_weights_are_kept_in_float32(train_mahjong, kind, dtype):
    policy = torch.nn.Linear(2, 2).to(torch.bfloat16)
    policy.config = SimpleNamespace(type=kind)
    make = train_mahjong.with_fp32_weights(lambda **_: policy)
    assert make(cfg=None).weight.dtype == dtype


LEGACY_EMA = {
    "enable": False,
    "decay": None,
    "update_after_step": 0,
    "inv_gamma": 1.0,
    "power": 0.75,
    "min_decay": 0.0,
    "max_decay": 0.9999,
    "use_for_eval": True,
}


def train_config(tmp_path, ema) -> Path:
    """An ACT train_config.json as lerobot-train saves it, with the given ema."""
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.act.configuration_act import ACTConfig

    cfg = TrainPipelineConfig(dataset=DatasetConfig(repo_id="x"), policy=ACTConfig())
    cfg._save_pretrained(tmp_path)
    path = tmp_path / "train_config.json"
    config = json.loads(path.read_text())
    config["ema"] = ema
    path.write_text(json.dumps(config))
    return path


def test_a_disabled_legacy_ema_migrates_to_a_config_lerobot_parses(
    train_mahjong, tmp_path
):
    from draccus.utils import DecodingError
    from lerobot.configs.train import TrainPipelineConfig

    path = train_config(tmp_path, LEGACY_EMA)
    with pytest.raises(DecodingError):
        TrainPipelineConfig.from_pretrained(path)

    train_mahjong.migrate_legacy_ema(path)

    assert json.loads(path.read_text())["ema"] is None
    assert TrainPipelineConfig.from_pretrained(path).ema is None


@pytest.mark.parametrize("ema", [None, {"type": "constant", "decay": 0.99}])
def test_a_current_ema_is_left_as_saved(train_mahjong, tmp_path, ema):
    path = train_config(tmp_path, ema)
    saved = path.read_text()
    train_mahjong.migrate_legacy_ema(path)
    assert path.read_text() == saved


def test_an_enabled_legacy_ema_is_refused(train_mahjong, tmp_path):
    path = train_config(tmp_path, {**LEGACY_EMA, "enable": True})
    saved = path.read_text()
    with pytest.raises(ValueError, match="EMA"):
        train_mahjong.migrate_legacy_ema(path)
    assert path.read_text() == saved


def test_main_migrates_the_config_it_is_given(train_mahjong, monkeypatch, tmp_path):
    path = train_config(tmp_path, LEGACY_EMA)
    lerobot_train = train_mahjong.lerobot_train
    monkeypatch.setattr(lerobot_train, "main", lambda: None)
    monkeypatch.setattr(lerobot_train, "make_policy", lerobot_train.make_policy)
    monkeypatch.delenv("MAHJONG_MPS_TRAINING", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["lerobot_train_mahjong.py", "--resume=true", f"--config_path={path}"],
    )
    train_mahjong.main()
    assert json.loads(path.read_text())["ema"] is None
