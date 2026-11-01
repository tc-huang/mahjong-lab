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

import argparse

import pytest

from mahjong_lab.dataset_names import MOVES, dataset_name, hub_name_mismatch, run_name


def args(**changed) -> argparse.Namespace:
    base = {
        "task": "tray", "num_tiles": 7, "faces": "twos", "physics": "isaacsim_physx",
        "perturb": False, "detour": False, "vary": False, "start_offset_deg": 0.0,
        "seed": 0, "arm_shift_mm": 0.0, "arm_turn_deg": 0.0, "cam_shift_mm": 0.0,
        "cam_turn_deg": 0.0, "tray_shift_mm": 0.0, "tray_turn_deg": 0.0,
        "renderer": "engine", "mirabilis_quality": "newton",
    }  # fmt: skip
    return argparse.Namespace(**(base | changed))


@pytest.mark.parametrize(
    "changed, name",
    [
        ({}, "mahjong_v1_tray07_twos_physx"),
        (
            {"detour": True, "vary": True, "start_offset_deg": 5.0},
            "mahjong_v1_tray07_twos_physx_detour_vary_off5",
        ),
        ({"start_offset_deg": 2.5}, "mahjong_v1_tray07_twos_physx_off2.5"),
        (
            {"perturb": True, "start_offset_deg": 5.0},
            "mahjong_v1_tray07_twos_physx_perturb_off5",
        ),
        (
            {"vary": True, "arm_shift_mm": 10.0, "start_offset_deg": 5.0},
            "mahjong_v1_tray07_twos_physx_vary_moves_off5",
        ),
        ({"tray_turn_deg": 3.0}, "mahjong_v1_tray07_twos_physx_moves"),
        ({"seed": 400}, "mahjong_v1_tray07_twos_physx_seed400"),
        ({"task": "reach", "faces": None}, "mahjong_v1_reach07_physx"),
        ({"task": "stand_rack"}, "mahjong_v1_stand_rack07_twos_physx"),
        ({"physics": "ovphysx"}, "mahjong_v1_tray07_twos_ovphysx"),
        (
            {
                "physics": "newton_mjwarp",
                "renderer": "mirabilis",
                "mirabilis_quality": "high",
            },
            "mahjong_v1_tray07_twos_newton_mirabilis-high",
        ),
    ],
)
def test_the_name_follows_the_arguments(changed, name):
    assert dataset_name(args(**changed)) == name


def test_every_engine_has_a_name():
    for physics in ("isaacsim_physx", "newton_mjwarp", "ovphysx"):
        dataset_name(args(physics=physics))


def test_the_hub_repo_is_named_as_the_dataset():
    name = "mahjong_v1_tray07_twos_physx"
    assert hub_name_mismatch(f"u/{name}", name) is None
    assert f"u/{name}" in hub_name_mismatch("u/mahjong_v1_tray07_twos", name)


def test_every_scene_move_is_a_move():
    for move in MOVES:
        assert dataset_name(args(**{move: 1.0})).endswith("_moves")


def test_a_models_runs_take_its_name():
    model = "tc-huang/pi05_mahjong_v1_tray07_twos_physx_vary_off5"
    assert run_name(model, "main", "dagger") == (
        "pi05_mahjong_v1_tray07_twos_physx_vary_off5_dagger"
    )
    assert run_name(model, "step-030000", "eval") == (
        "pi05_mahjong_v1_tray07_twos_physx_vary_off5_eval_step-030000"
    )
    with pytest.raises(ValueError):
        run_name(model, "main", "record")


def test_a_run_of_other_steps_names_them():
    model = "u/pi05_mahjong_v1_tray07_twos_physx"
    assert (
        run_name(model, "main", "eval", "10")
        == "pi05_mahjong_v1_tray07_twos_physx_eval"
    )
    assert run_name(model, "step-1", "eval", "5") == (
        "pi05_mahjong_v1_tray07_twos_physx_eval_step-1_chunkexec5"
    )
