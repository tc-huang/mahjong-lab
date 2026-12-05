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

"""Mahjong-specific LeRobot training support for split images, SmolVLA's
weights and MPS.

The pinned LeRobot supports bf16 autocast natively through
--accelerator.mixed_precision=bf16. This entry point registers the
split-camera preprocessor, puts it back into processors that lerobot-train
rebuilds from a policy's config (FineART-VLA's recipe), keeps SmolVLA's
weights in float32, spreads --max_eval_samples over all the held-out
episodes, applies the measured MPS training fixes and migrates the
train_config.json of a checkpoint saved by LeRobot before 0.7.0. Arguments
are passed through to lerobot-train.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from lerobot.configs import parser
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.scripts import lerobot_train
from lerobot.utils.feature_utils import dataset_to_policy_features

# Also registers the preprocessor step a checkpoint may name.
from models import split_camera


def clip_grad_norm_by_dot(parameters, max_norm: float) -> torch.Tensor:
    """Clip the MPS gradients using dot products instead of per-tensor norms."""
    grads = [p.grad for p in parameters if p.grad is not None]
    squares = torch.stack([torch.dot(g.reshape(-1), g.reshape(-1)) for g in grads])
    total = squares.sum().sqrt()
    coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
    for g in grads:
        g.mul_(coef)
    return total


ACCELERATOR_CLIP = Accelerator.clip_grad_norm_


def clip_on_mps(self: Accelerator, parameters, max_norm, norm_type=2):
    """Use dot-product clipping on MPS and the original method elsewhere."""
    if self.device.type != "mps" or norm_type != 2:
        return ACCELERATOR_CLIP(self, parameters, max_norm, norm_type)
    self.unscale_gradients()
    return clip_grad_norm_by_dot(parameters, max_norm)


def emptying_mps_cache(save):
    """Free cached MPS memory before copying a checkpoint to the CPU."""

    def wrapped(*args, **kwargs):
        torch.mps.synchronize()
        torch.mps.empty_cache()
        return save(*args, **kwargs)

    return wrapped


def with_split_images(make):
    """Add images created by a checkpoint's split_camera preprocessor.

    With --policy.type and --policy.pretrained_path, LeRobot fills empty
    input_features from the dataset. The extra image exists only after the
    preprocessor runs, so it must be added to the model's input features.
    """

    def wrapped(*args, **kwargs):
        cfg = kwargs["cfg"] if "cfg" in kwargs else args[0]
        ds_meta = kwargs.get("ds_meta")
        saved = split_step_of(cfg.pretrained_path)
        if not cfg.input_features and ds_meta is not None and saved is not None:
            step = split_camera.SplitCameraProcessorStep(**saved["config"])
            image = (3, *step.size)
            features = {}
            for key, f in dataset_to_policy_features(ds_meta.features).items():
                if f.type is FeatureType.ACTION:
                    continue
                if key == step.source or key in step.padded:
                    f = PolicyFeature(type=f.type, shape=image)
                features[key] = f
                if key == step.source:
                    for region in step.regions:
                        features[region] = PolicyFeature(FeatureType.VISUAL, image)
            cfg.input_features = features
            print(
                f"Input features with the split images: {list(features)}",
                flush=True,
            )
        return make(*args, **kwargs)

    return wrapped


def split_step_of(pretrained_path) -> dict | None:
    """The split_camera step of the checkpoint at pretrained_path's
    preprocessor, as saved, or None."""
    pre = (
        Path(pretrained_path) / "policy_preprocessor.json" if pretrained_path else None
    )
    if pre is None or not pre.exists():
        return None
    steps = json.loads(pre.read_text())["steps"]
    return next((s for s in steps if s["registry_name"] == split_camera.NAME), None)


def with_split_processor(make):
    """Put a checkpoint's split_camera step into processors built without it.

    lerobot-train rebuilds a policy's processors from its config, not from
    pretrained_path's policy_preprocessor.json, when the policy has a language
    recipe, as FineART-VLA does. The split step that models.split_camera put
    into that file would then be lost, while with_split_images still gives
    the model the split images' inputs. The step goes where edit_checkpoint
    puts it, after the first, so the checkpoints saved carry it too.
    """

    def wrapped(*args, **kwargs):
        pre, post = make(*args, **kwargs)
        cfg = kwargs["policy_cfg"] if "policy_cfg" in kwargs else args[0]
        saved = split_step_of(cfg.pretrained_path)
        has = any(
            isinstance(s, split_camera.SplitCameraProcessorStep) for s in pre.steps
        )
        if saved is not None and not has:
            step = split_camera.SplitCameraProcessorStep(**saved["config"])
            pre.steps = [*pre.steps[:1], step, *pre.steps[1:]]
            print("Put the split_camera step back into the preprocessor", flush=True)
        return pre, post

    return wrapped


def with_fp32_weights(make):
    """Keep a SmolVLA's weights, and so AdamW's state, in float32.

    SmolVLA loads its VLM and action expert in bf16, which rounds away the
    small updates of a decayed learning rate, as policy.dtype=bfloat16 does
    to pi0.5 (docs/mahjong_pitfalls.md). bf16 autocast still runs the matmuls
    in bf16.
    """

    def wrapped(*args, **kwargs):
        policy = make(*args, **kwargs)
        if policy.config.type == "smolvla":
            policy.to(torch.float32)
        return policy

    return wrapped


def spread(count: int, frames: int) -> list[int]:
    """count indices spaced evenly over frames, the first and the last
    included; all of them when count is not less."""
    if count >= frames:
        return list(range(frames))
    return np.linspace(0, frames - 1, count).round().astype(int).tolist()


def with_spread_eval(make):
    """Take --max_eval_samples evenly from all the held-out frames.

    LeRobot 0.7.0 keeps each task's first max_eval_samples / tasks frames,
    the start of one held-out episode per task, so its eval loss sees
    hardly more than the approach. This builds the eval dataloader from all
    held-out frames and keeps max_eval_samples of them spaced evenly, about
    as many from each episode and from every part of it.
    """

    def wrapped(cfg, *args, **kwargs):
        count = cfg.max_eval_samples
        if count <= 0:
            return make(cfg, *args, **kwargs)
        cfg.max_eval_samples = 0
        try:
            train, evaluation = make(cfg, *args, **kwargs)
        finally:
            cfg.max_eval_samples = count
        if evaluation is None:
            return train, evaluation
        kept = spread(count, len(evaluation.dataset))
        print(
            f"Eval: {len(kept)} of {len(evaluation.dataset)} held-out frames,"
            " spaced evenly",
            flush=True,
        )
        evaluation = torch.utils.data.DataLoader(
            torch.utils.data.Subset(evaluation.dataset, kept),
            batch_size=evaluation.batch_size,
            shuffle=False,
            num_workers=evaluation.num_workers,
            collate_fn=evaluation.collate_fn,
            pin_memory=evaluation.pin_memory,
            drop_last=False,
            prefetch_factor=evaluation.prefetch_factor,
            persistent_workers=evaluation.persistent_workers,
            multiprocessing_context=evaluation.multiprocessing_context,
            generator=evaluation.generator,
        )
        return train, evaluation

    return wrapped


def migrate_legacy_ema(config_path: Path) -> None:
    """Rewrite the ema section of a pre-0.7.0 train_config.json in place.

    LeRobot 0.7.0 selects the EMA by --ema.type and rejects the older
    {"enable": ...} section, so such a checkpoint cannot be resumed as saved.
    A disabled EMA becomes null. An enabled one is refused: its averages were
    saved in the older format, which LeRobot 0.7.0 does not load.
    """
    config = json.loads(config_path.read_text())
    ema = config.get("ema")
    if not isinstance(ema, dict) or "enable" not in ema:
        return
    if ema["enable"]:
        raise ValueError(
            f"{config_path} trained with an EMA, which LeRobot 0.7.0 cannot resume"
        )
    config["ema"] = None
    config_path.write_text(json.dumps(config, indent=4))
    print(f"Migrated the legacy ema section of {config_path}", flush=True)


def main() -> None:
    config_path = parser.parse_arg("config_path")
    if config_path and Path(config_path).is_file():
        migrate_legacy_ema(Path(config_path))
    lerobot_train.make_policy = with_fp32_weights(
        with_split_images(lerobot_train.make_policy)
    )
    lerobot_train.make_pre_post_processors = with_split_processor(
        lerobot_train.make_pre_post_processors
    )
    lerobot_train.make_dataloaders = with_spread_eval(lerobot_train.make_dataloaders)
    if os.environ.get("MAHJONG_MPS_TRAINING") == "1":
        Accelerator.clip_grad_norm_ = clip_on_mps  # type: ignore[method-assign]
        lerobot_train.save_checkpoint = emptying_mps_cache(
            lerobot_train.save_checkpoint
        )
    lerobot_train.main()


if __name__ == "__main__":
    main()
