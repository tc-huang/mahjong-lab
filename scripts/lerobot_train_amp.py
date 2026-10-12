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
"""

from dataclasses import asdict

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from lerobot.optim.optimizers import AdamWConfig
from lerobot.scripts.lerobot_train import train
from lerobot.utils.import_utils import register_third_party_plugins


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
    accelerator = Accelerator(
        step_scheduler_with_optimizer=False,
        mixed_precision="bf16",
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    train(accelerator=accelerator)


if __name__ == "__main__":
    main()
