"""lerobot-train with bf16 autocast over float32 weights.

LeRobot 0.6.1 turns pi0.5's autocast on only with policy.dtype=bfloat16,
which also stores Gemma and the action expert in bf16, where pi0.5's
learning rate rounds most AdamW updates away (scripts/train_lerobot.sh).
This keeps the weights, gradients and optimizer state in float32 and runs
the forward and backward under Accelerate's bf16 autocast: the Accelerator
lerobot-train builds itself, with mixed_precision="bf16". The arguments are
lerobot-train's.
"""

from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from lerobot.scripts.lerobot_train import train
from lerobot.utils.import_utils import register_third_party_plugins


def main() -> None:
    register_third_party_plugins()
    accelerator = Accelerator(
        step_scheduler_with_optimizer=False,
        mixed_precision="bf16",
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    train(accelerator=accelerator)


if __name__ == "__main__":
    main()
