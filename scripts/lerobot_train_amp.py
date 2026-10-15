"""lerobot-train with bf16 autocast over float32 weights.

LeRobot 0.6.1 turns pi0.5's autocast on only with policy.dtype=bfloat16,
which also stores Gemma and the action expert in bf16, where pi0.5's
learning rate rounds most AdamW updates away (scripts/train_lerobot.sh).
This keeps the weights, gradients and optimizer state in float32 and runs
the forward and backward under Accelerate's bf16 autocast: the Accelerator
lerobot-train builds itself, with mixed_precision="bf16". The arguments are
lerobot-train's.

On CUDA and MPS, AdamW is built fused: one kernel reads and writes each
parameter, gradient and moment once a step, where the default multi-tensor
AdamW runs each of its operations as a pass of its own over all of them,
memory-bound for pi0.5's four billion float32 parameters. The update is the
same algorithm; only the order of floating-point operations differs.
LeRobot's AdamWConfig has no such option, so its build is replaced here.

LAYER_COMPILE=1 compiles pi0.5 one layer at a time, for MPS, where
policy.compile_model's whole forward does not build: its backward sums the
time condition's gradient from all 38 adaRMS norms in one Metal kernel, past
Metal's 31 buffers. Compiled are compute_layer_complete, Gemma's and the
action expert's layer together, and SigLIP's encoder layer; the sums across
layers stay in eager autograd. On an M5 Max with torch 2.14.1, batch 8 of
pi0.5 with front_cam split took 2.82 s a step, against 3.25 s eager
(outputs/v1_tray07/mac_train_bench). Use it with policy.compile_model=false.

DROP_ANCHORS, a JSON list of frame indices (src/data/hover_dwell.py),
leaves those frames out of the frames lerobot-train samples a chunk from;
they still fill the chunks of the frames before them.

STATE_NOISE_DEG adds, to each training sample's observation.state, normal
noise of that standard deviation on the arm's joints, in the dataset's
degrees; the gripper, the actions and the evaluation split stay as they
are. pi0.5 trained on the pushed tray07_twos data went down only from the
exact hover pose its state matched, held over the tile a few degrees off
it, and changed nothing with either camera blacked out
(experiments/mahjong): with the state blurred, where the tile lies has to
come from the cameras.
"""

import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets import EpisodeAwareSampler, LeRobotDataset
from lerobot.optim.optimizers import AdamWConfig
from lerobot.scripts import lerobot_train
from lerobot.scripts.lerobot_train import train
from lerobot.utils.feature_utils import dataset_to_policy_features
from lerobot.utils.import_utils import register_third_party_plugins

# Also registers the preprocessor step a checkpoint may name.
from env.lightbox import split_camera


def dropping_sampler(dropped: set[int]) -> type[EpisodeAwareSampler]:
    """EpisodeAwareSampler without the frames of dropped, their index in the
    dataset."""

    class Sampler(EpisodeAwareSampler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            absolute = self._absolute_to_relative
            self._absolute_to_relative = None
            frames = np.array(
                [self._frame_index(k) for k in range(self._num_frames)], dtype=np.int64
            )
            self._absolute_to_relative = absolute
            self._kept = frames[~np.isin(frames, np.fromiter(dropped, np.int64))]
            print(
                f"Sampler leaves out {self._num_frames - len(self._kept)} "
                f"of {self._num_frames} frames",
                flush=True,
            )
            self._num_frames = len(self._kept)

        def _frame_index(self, position: int) -> int:
            if not hasattr(self, "_kept"):
                return super()._frame_index(position)
            absolute = int(self._kept[position])
            if self._absolute_to_relative is not None:
                return self._absolute_to_relative[absolute]
            return absolute

    return Sampler


ARM_JOINTS = 5
"""The state's joints but the last, the gripper."""


class NoisyStateDataset(LeRobotDataset):
    """A LeRobotDataset whose items' arm joint states move by normal noise
    of state_noise_deg each time an item is read. A class of this module's
    own, so that the DataLoader's workers, which LeRobot spawns, can
    unpickle the dataset."""

    state_noise_deg = 0.0

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        if isinstance(item, dict) and "observation.state" in item:
            state = item["observation.state"].clone()
            state[..., :ARM_JOINTS] += self.state_noise_deg * torch.randn_like(
                state[..., :ARM_JOINTS]
            )
            item["observation.state"] = state
        return item


def with_state_noise(dataset: LeRobotDataset, sigma: float) -> NoisyStateDataset:
    """dataset as a NoisyStateDataset of sigma degrees."""
    if type(dataset) is not LeRobotDataset:
        raise TypeError(
            f"state noise takes a LeRobotDataset, not {type(dataset).__name__}"
        )
    dataset.__class__ = NoisyStateDataset
    dataset.state_noise_deg = sigma
    return dataset


def noisy_train_split(make, sigma: float):
    """make_train_eval_datasets, the train split's state noisy."""

    def wrapped(cfg):
        train_set, eval_set = make(cfg)
        print(f"State noise {sigma} deg on the arm's joints", flush=True)
        return with_state_noise(train_set, sigma), eval_set

    return wrapped


def build_adamw(self: AdamWConfig, params) -> torch.optim.Optimizer:
    """AdamWConfig.build, fused on CUDA and MPS."""
    kwargs = asdict(self)
    kwargs.pop("grad_clip_norm")
    fused = torch.cuda.is_available() or torch.backends.mps.is_available()
    optimizer = torch.optim.AdamW(params, fused=fused, **kwargs)
    print(f"AdamW fused={optimizer.defaults['fused']}", flush=True)
    return optimizer


def clip_grad_norm_by_dot(parameters, max_norm: float) -> torch.Tensor:
    """torch.nn.utils.clip_grad_norm_ at norm 2, each gradient's squared
    norm taken as its dot product with itself. On MPS, where PyTorch has no
    foreach kernels, clip_grad_norm_ takes vector_norm of each of pi0.5's 813
    gradients one by one, 4.3 s a step on an M5 Max; the dot products take
    0.035 s."""
    grads = [p.grad for p in parameters if p.grad is not None]
    squares = torch.stack([torch.dot(g.reshape(-1), g.reshape(-1)) for g in grads])
    total = squares.sum().sqrt()
    coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
    for g in grads:
        g.mul_(coef)
    return total


def clip_on_mps(self: Accelerator, parameters, max_norm, norm_type=2):
    """Accelerator.clip_grad_norm_, by clip_grad_norm_by_dot on MPS at norm
    2; elsewhere as it was."""
    if self.device.type != "mps" or norm_type != 2:
        return ACCELERATOR_CLIP(self, parameters, max_norm, norm_type)
    self.unscale_gradients()
    return clip_grad_norm_by_dot(parameters, max_norm)


ACCELERATOR_CLIP = Accelerator.clip_grad_norm_


def emptying_mps_cache(save):
    """save, MPS's cached free blocks returned to macOS first. Saving copies
    the float32 weights and AdamW's moments, about 50 GB for pi0.5, to the
    CPU; with MPS holding twice what it had allocated in its cache, a Mac of
    128 GB swapped gigabytes at each save."""

    def wrapped(*args, **kwargs):
        torch.mps.synchronize()
        torch.mps.empty_cache()
        return save(*args, **kwargs)

    return wrapped


def with_split_images(make):
    """make_policy, given the images the pretrained checkpoint's split_camera
    step makes, when the command line gave no input_features.

    With --policy.type and --policy.pretrained_path, as
    scripts/train_lerobot.sh starts pi0.5, make_policy fills empty
    input_features from the dataset's, and pi0.5 reads only the images
    those list: front_cam_right, which only the preprocessor makes, went
    unread. This lists the dataset's inputs with each region the step cuts
    from its source after the source, the source and padded images at the
    step's size. The checkpoint's own config.json is no guide: pi05_base's
    names openpi's cameras and a 32-wide state."""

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


def compile_layers() -> None:
    """Compile pi0.5's layer functions in place of its whole forward."""
    import torch._dynamo
    from lerobot.policies.pi05 import modeling_pi05
    from transformers.models.siglip import modeling_siglip

    # Room for a graph per layer, should Dynamo specialize on each of the
    # 18 Gemma and 27 SigLIP layers, before it falls back to eager.
    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.cache_size_limit = 64
    modeling_pi05.compute_layer_complete = torch.compile(
        modeling_pi05.compute_layer_complete
    )
    layer = modeling_siglip.SiglipEncoderLayer
    layer.forward = torch.compile(layer.forward)  # type: ignore[method-assign]
    print("Compiled pi0.5 layer by layer", flush=True)


def main() -> None:
    register_third_party_plugins()
    AdamWConfig.build = build_adamw  # type: ignore[method-assign]
    Accelerator.clip_grad_norm_ = clip_on_mps  # type: ignore[method-assign]
    lerobot_train.make_policy = with_split_images(lerobot_train.make_policy)
    if torch.backends.mps.is_available():
        lerobot_train.save_checkpoint = emptying_mps_cache(
            lerobot_train.save_checkpoint
        )
    if os.environ.get("LAYER_COMPILE") == "1":
        compile_layers()
    if os.environ.get("DROP_ANCHORS"):
        with open(os.environ["DROP_ANCHORS"]) as f:
            dropped = set(json.load(f))
        lerobot_train.EpisodeAwareSampler = dropping_sampler(dropped)  # type: ignore[misc]
    if os.environ.get("STATE_NOISE_DEG"):
        lerobot_train.make_train_eval_datasets = noisy_train_split(
            lerobot_train.make_train_eval_datasets,
            float(os.environ["STATE_NOISE_DEG"]),
        )
    accelerator = Accelerator(
        step_scheduler_with_optimizer=False,
        mixed_precision="bf16",
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    train(accelerator=accelerator)


if __name__ == "__main__":
    main()
