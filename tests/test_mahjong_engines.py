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

"""Run in Isaac Lab's environment: each physics engine's preset, its
cameras' renderer, and whether the scripted policy adds the servo's Coulomb
friction back on it."""

from types import SimpleNamespace

import pytest

pytest.importorskip("isaaclab")

from isaaclab.sim import SimulationCfg
from isaaclab_newton.physics import NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_tasks.utils.hydra import resolve_presets

from mahjong_lab.runtime import PHYSICS, RENDERER
from mahjong_lab.scripted.bridge import coulomb
from mahjong_lab.tasks.common.scene_cfg import PhysicsCfg

ENGINES = {
    "isaacsim_physx": PhysxCfg,
    "newton_mjwarp": NewtonCfg,
    "ovphysx": OvPhysxCfg,
}


def test_every_engine_has_a_renderer():
    assert set(PHYSICS) == set(ENGINES)


@pytest.mark.parametrize("physics", list(ENGINES))
def test_each_engine_resolves_to_its_physics(physics):
    cfg = resolve_presets(SimulationCfg(physics=PhysicsCfg()), (physics,))

    assert type(cfg.physics) is ENGINES[physics]


def test_ovphysx_renders_with_ovrtx():
    # OvPhysX cannot share a process with Kit, so not isaacsim_rtx.
    assert RENDERER["ovphysx"] == "ovrtx"


@pytest.mark.parametrize(
    ("physics", "has_it"),
    [("isaacsim_physx", False), ("newton_mjwarp", True), ("ovphysx", True)],
)
def test_the_policy_adds_the_friction_back_where_the_engine_has_it(physics, has_it):
    env = SimpleNamespace(
        cfg=SimpleNamespace(sim=SimpleNamespace(physics=ENGINES[physics]()))
    )

    assert coulomb(env) is has_it
