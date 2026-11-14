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

"""Mahjong-specific LeRobot training support for split images and MPS.

The pinned LeRobot supports bf16 autocast natively through
--accelerator.mixed_precision=bf16. This entry point only registers the
split-camera preprocessor, applies the measured MPS training fixes and, with
FREEZE_LANGUAGE_MODEL=1, freezes pi0.5's Gemma language model. On a resume
it first gives the checkpoint's optimizer param groups the run's fused flag.
Arguments are passed through to lerobot-train.
"""

import json
import os
import sys
from pathlib import Path

import torch
from accelerate import Accelerator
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
        pre = (
            Path(cfg.pretrained_path) / "policy_preprocessor.json"
            if cfg.pretrained_path
            else None
        )
        if not cfg.input_features and ds_meta is not None and pre and pre.exists():
            steps = json.loads(pre.read_text())["steps"]
            split = [s for s in steps if s["registry_name"] == split_camera.NAME]
            if split:
                step = split_camera.SplitCameraProcessorStep(**split[0]["config"])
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


# pi0.5's Gemma 2B: its layers and final norm, its token embeddings, and the
# lm_head pi0.5 never calls. SigLIP (vision_tower), the multi-modal projector,
# the action expert and the action and time projections are not matched.
LANGUAGE_MODEL = (".paligemma.model.language_model.", ".paligemma.lm_head.")


def freeze_language_model(policy: torch.nn.Module) -> tuple[int, int]:
    """Stop pi0.5's language model from training; return how many parameters
    were frozen and how many still train."""
    frozen = trainable = 0
    for name, param in policy.named_parameters():
        if any(part in name for part in LANGUAGE_MODEL):
            param.requires_grad_(False)
            frozen += param.numel()
        elif param.requires_grad:
            trainable += param.numel()
    if not frozen:
        raise ValueError(
            "FREEZE_LANGUAGE_MODEL=1, but the policy has no pi0.5 language model"
        )
    return frozen, trainable


def with_language_model_frozen(make):
    """Freeze the language model of each policy make returns."""

    def wrapped(*args, **kwargs):
        policy = make(*args, **kwargs)
        frozen, trainable = freeze_language_model(policy)
        print(
            f"Language model frozen: {frozen:,} parameters; {trainable:,} train",
            flush=True,
        )
        return policy

    return wrapped


def last_value(argv: list[str], key: str) -> str | None:
    """The value of the last --key=value in argv, as lerobot-train takes it."""
    found = None
    for arg in argv:
        if arg.startswith(f"--{key}="):
            found = arg.split("=", 1)[1]
    return found


def match_saved_fused(argv: list[str]) -> bool:
    """On a resume, give the checkpoint's optimizer param groups the fused
    flag this run builds its AdamW with; return whether they changed.

    A run that took pi0.5's optimizer preset saved fused as None, while the
    resumed run's --optimizer.fused=true makes it True, and LeRobot refuses to
    load None into a bool. The flag picks the kernel only, not the state.
    Sharded runs keep their optimizer state elsewhere and are left alone.
    """
    if last_value(argv, "resume") != "true":
        return False
    config, fused = last_value(argv, "config_path"), last_value(argv, "optimizer.fused")
    if config is None or fused not in ("true", "false"):
        return False
    groups_path = (
        Path(config).parent.parent / "training_state" / "optimizer_param_groups.json"
    )
    if not groups_path.is_file():
        return False
    groups = json.loads(groups_path.read_text())
    if not any(group.get("fused", False) is None for group in groups):
        return False
    for group in groups:
        if group.get("fused", False) is None:
            group["fused"] = fused == "true"
    temporary = groups_path.with_name(f"{groups_path.name}.{os.getpid()}")
    temporary.write_text(json.dumps(groups))
    os.replace(temporary, groups_path)
    print(f"Saved optimizer param groups now fused={fused}", flush=True)
    return True


def main() -> None:
    match_saved_fused(sys.argv[1:])
    lerobot_train.make_policy = with_split_images(lerobot_train.make_policy)
    if os.environ.get("FREEZE_LANGUAGE_MODEL") == "1":
        lerobot_train.make_policy = with_language_model_frozen(
            lerobot_train.make_policy
        )
    if os.environ.get("MAHJONG_MPS_TRAINING") == "1":
        Accelerator.clip_grad_norm_ = clip_on_mps  # type: ignore[method-assign]
        lerobot_train.save_checkpoint = emptying_mps_cache(
            lerobot_train.save_checkpoint
        )
    lerobot_train.main()


if __name__ == "__main__":
    main()
