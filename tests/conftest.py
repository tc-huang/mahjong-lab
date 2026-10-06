"""Options for the tests that run the mahjong scene in Isaac Lab."""

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--physics",
        default="newton_mjwarp",
        help="isaacsim_physx needs Isaac Sim; newton_mjwarp runs kit-less",
    )
    parser.addoption("--device", default="cpu", help="e.g. cuda:0")


@pytest.fixture(scope="session")
def physics(request) -> str:
    return request.config.getoption("--physics")


@pytest.fixture(scope="session")
def device(request) -> str:
    return request.config.getoption("--device")


@pytest.fixture(scope="session")
def isaac_session(physics, device):
    """Kit for PhysX, started once: it cannot start twice in a process."""
    from env.mahjong.tools.runtime import session

    with session(physics, device):
        yield
