"""lerobot-train with bf16 autocast over float32 weights.

LeRobot 0.6.1 turns pi0.5's autocast on only with policy.dtype=bfloat16,
which also stores Gemma and the action expert in bf16, where pi0.5's
learning rate rounds most AdamW updates away (scripts/train_lerobot.sh).
This keeps the weights, gradients and optimizer state in float32 and runs
the forward and backward under Accelerate's bf16 autocast: the Accelerator
lerobot-train builds itself, with mixed_precision="bf16". The arguments are
lerobot-train's.

On CUDA, AdamW is built fused: one kernel reads and writes each parameter,
gradient and moment once a step, where the default multi-tensor AdamW runs
each of its operations as a pass of its own over all of them, memory-bound
for pi0.5's four billion float32 parameters. The update is the same
algorithm; only the order of floating-point operations differs. LeRobot's
AdamWConfig has no such option, so its build is replaced here.

DROP_ANCHORS, a JSON list of frame indices (src/data/hover_dwell.py),
leaves those frames out of the frames lerobot-train samples a chunk from;
they still fill the chunks of the frames before them.
"""

import json
import os
from dataclasses import asdict

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from lerobot.datasets import EpisodeAwareSampler
from lerobot.optim.optimizers import AdamWConfig
from lerobot.scripts import lerobot_train
from lerobot.scripts.lerobot_train import train
from lerobot.utils.import_utils import register_third_party_plugins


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


def build_adamw(self: AdamWConfig, params) -> torch.optim.Optimizer:
    """AdamWConfig.build, fused on CUDA."""
    kwargs = asdict(self)
    kwargs.pop("grad_clip_norm")
    optimizer = torch.optim.AdamW(params, fused=torch.cuda.is_available(), **kwargs)
    print(f"AdamW fused={optimizer.defaults['fused']}", flush=True)
    return optimizer


def main() -> None:
    register_third_party_plugins()
    AdamWConfig.build = build_adamw  # type: ignore[method-assign]
    if os.environ.get("DROP_ANCHORS"):
        with open(os.environ["DROP_ANCHORS"]) as f:
            dropped = set(json.load(f))
        lerobot_train.EpisodeAwareSampler = dropping_sampler(dropped)  # type: ignore[misc]
    accelerator = Accelerator(
        step_scheduler_with_optimizer=False,
        mixed_precision="bf16",
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    train(accelerator=accelerator)


if __name__ == "__main__":
    main()
