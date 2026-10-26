import torch
from lerobot.policies.pretrained import PreTrainedPolicy
from torch import Tensor

from .configuration_dummy import DummyConfig


class DummyPolicy(PreTrainedPolicy):
    """Acts without looking: a constant action, or one drawn uniformly from
    [low, high] each step from torch's global generator, which lerobot-eval
    seeds with --seed."""

    config_class = DummyConfig
    name = "dummy"
    # Buffers are reached through nn.Module.__getattr__, which is typed
    # Tensor | Module; declaring them keeps the concrete type.
    value: Tensor
    low: Tensor
    high: Tensor

    def __init__(self, config: DummyConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config: DummyConfig = config
        assert config.action_feature is not None
        self.action_shape = tuple(config.action_feature.shape)
        dim = self.action_shape[-1]
        for name in ("value", "low", "high"):
            vector = torch.tensor(getattr(config, name), dtype=torch.float32)
            self.register_buffer(name, vector.expand(dim).clone(), persistent=False)

    def get_optim_params(self) -> dict:
        return {}

    def reset(self) -> None:
        pass

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        raise NotImplementedError("the dummy policy has nothing to train")

    def _batch_size(self, batch: dict[str, Tensor]) -> int:
        for key in self.config.input_features:
            if isinstance(batch.get(key), Tensor):
                return batch[key].shape[0]
        raise ValueError(
            f"the batch has none of the inputs {list(self.config.input_features)}"
        )

    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        shape = (self._batch_size(batch), *self.action_shape)
        if self.config.mode == "constant":
            return self.value.expand(shape).clone()
        uniform = torch.rand(shape, device=self.low.device)
        return self.low + (self.high - self.low) * uniform

    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        return self.select_action(batch).unsqueeze(1)
