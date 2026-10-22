from dataclasses import dataclass, field
from typing import Literal

from lerobot.configs.policies import PreTrainedConfig
from lerobot.optim.optimizers import AdamWConfig, OptimizerConfig
from lerobot.optim.schedulers import LRSchedulerConfig


@PreTrainedConfig.register_subclass("dummy")
@dataclass
class DummyConfig(PreTrainedConfig):
    mode: Literal["constant", "random"] = "constant"
    value: list[float] = field(default_factory=lambda: [0.0])
    low: list[float] = field(default_factory=lambda: [-1.0])
    high: list[float] = field(default_factory=lambda: [1.0])

    def __post_init__(self):
        super().__post_init__()
        if self.mode not in ("constant", "random"):
            raise ValueError(f"mode is constant or random, not {self.mode!r}")
        if len(self.low) != len(self.high) or any(
            lo > hi for lo, hi in zip(self.low, self.high, strict=True)
        ):
            raise ValueError(f"low {self.low} must not exceed high {self.high}")

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> None:
        return None

    @property
    def reward_delta_indices(self) -> None:
        return None

    def get_optimizer_preset(self) -> OptimizerConfig:
        return AdamWConfig()

    def get_scheduler_preset(self) -> LRSchedulerConfig | None:
        return None

    def validate_features(self) -> None:
        if self.action_feature is None:
            raise ValueError("the dummy policy needs an action feature")
        dim = self.action_feature.shape[-1]
        for name in ("value", "low", "high"):
            if len(getattr(self, name)) not in (1, dim):
                raise ValueError(
                    f"{name} has {len(getattr(self, name))} numbers; "
                    f"give one or {dim}, as many as the action has"
                )
