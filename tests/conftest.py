"""Options for the tests that run the mahjong scene in Isaac Lab."""

from contextlib import ExitStack

import pytest

_kit = ExitStack()


def pytest_addoption(parser):
    parser.addoption(
        "--physics",
        default="newton_mjwarp",
        help="isaacsim_physx needs Isaac Sim; newton_mjwarp and ovphysx run kit-less",
    )
    parser.addoption("--device", default="cpu", help="e.g. cuda:0")


def pytest_configure(config):
    """Kit, for isaacsim_physx, starts before the tests are collected: its
    USD extensions fail to load once anything, newton among them, has
    imported pxr. It starts once, as it cannot start twice in a process.
    ovphysx starts OVRTX here instead, for its cameras."""
    physics = config.getoption("--physics")
    if physics != "newton_mjwarp":
        from mahjong_lab.runtime import session

        _kit.enter_context(session(physics, config.getoption("--device")))


def pytest_unconfigure(config):
    _kit.close()


@pytest.fixture(scope="session")
def physics(request) -> str:
    return request.config.getoption("--physics")


@pytest.fixture(scope="session")
def device(request) -> str:
    return request.config.getoption("--device")
