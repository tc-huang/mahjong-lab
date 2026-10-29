import argparse

import pytest

from mahjong_lab.dataset_names import dataset_name, hub_name_mismatch


def args(**changed) -> argparse.Namespace:
    base = {
        "task": "tray", "num_tiles": 7, "faces": "twos", "physics": "isaacsim_physx",
        "detour": False, "vary": False, "start_offset_deg": 0.0,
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
