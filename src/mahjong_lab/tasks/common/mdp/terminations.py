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

"""The base of every mahjong task's outcome terms: one judge per step, shared
by the outcomes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import torch
from isaaclab.managers import ManagerTermBase, TerminationTermCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_OWNERS: WeakKeyDictionary[Any, dict[type, OutcomeTerm]] = WeakKeyDictionary()
"""Per env, the term of each OutcomeTerm subclass that holds its state."""


class OutcomeTerm(ManagerTermBase):
    """One of judge's outcomes, given as params["outcome"].

    Isaac Lab makes a term per outcome. The env's first term of a subclass
    owns the state and the step's verdict; the others read them, so judge
    runs once a step whichever outcomes the cfg keeps, and the counts have
    one copy. Each task's term gives setup, clear and judge.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        owners = _OWNERS.setdefault(env, {})
        self.owner = owners.setdefault(type(self), self)
        if self.owner is self:
            self.step = -1
            self.verdict: Any = None
            self.setup(env)

    def setup(self, env: ManagerBasedRLEnv) -> None:
        """The state judge reads and updates, zeroed. The env builds its
        events first, so episode_term, its spec among them, is there."""
        raise NotImplementedError

    def clear(self, ids: torch.Tensor | slice) -> None:
        """Zeroes the state of environments ids."""
        raise NotImplementedError

    def judge(self, env: ManagerBasedRLEnv) -> Any:
        """This step's verdict, with an attribute per outcome; updates the
        state."""
        raise NotImplementedError

    def reset(self, env_ids=None):
        if self.owner is self:
            self.clear(slice(None) if env_ids is None else env_ids)

    def __call__(self, env: ManagerBasedRLEnv, outcome: str) -> torch.Tensor:
        owner = self.owner
        # The env counts the step before computing its terminations.
        if owner.step != env.common_step_counter:
            owner.verdict = owner.judge(env)
            owner.step = env.common_step_counter
        return getattr(owner.verdict, outcome)
